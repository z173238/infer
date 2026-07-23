import os
import cv2
import torch
import numpy as np
from osgeo import gdal
from tqdm import tqdm
from multi_model_registration.warping import raster as warp_module


_COARSE_MINIMUM_CONTROLS = {
    "TRANSLATE": 1,
    "TRANSLATE_ONLY": 1,
    "AFFINE": 3,
    "POLY3": 10,
    "TPS": 4,
    "TRI": 4,
}


def minimum_coarse_controls(warp_method):
    """返回 Warp 后端的最低控制点数；未知方法沿用四点安全下限。"""

    return max(4, _COARSE_MINIMUM_CONTROLS.get(str(warp_method).upper(), 4))


# ==========================================
# 通用粗配准模块
# ==========================================
def get_image_stats(path, sample_size=4096):
    """
    计算图像的动态范围 (2% - 99%)，用于 GDAL VRT 拉伸。
    """
    if not os.path.exists(path): return 0, 255
    try:
        ds = gdal.Open(path)
        w, h = ds.RasterXSize, ds.RasterYSize

        # 为了速度，只读取中心区域采样
        sw = min(w, sample_size)
        sh = min(h, sample_size)
        x_off = (w - sw) // 2
        y_off = (h - sh) // 2

        arr = ds.GetRasterBand(1).ReadAsArray(x_off, y_off, sw, sh)
        ds = None

        arr = np.nan_to_num(arr)
        valid_mask = arr > 0  # 排除背景0值

        if valid_mask.sum() == 0:
            return 0, 255

        valid_pixels = arr[valid_mask]

        # 计算分位点
        p_min = float(np.percentile(valid_pixels, 1))  # 1% 处
        p_max = float(np.percentile(valid_pixels, 99))  # 99% 处，忽略极亮噪点

        if p_max <= p_min: p_max = p_min + 255

        return p_min, p_max
    except:
        return 0, 255


# ==========================================
# 分层递归粗配准 (集成 warp_module)
# ==========================================
def get_normalized_thumb(input_source, x_off, y_off, w_raw, h_raw, target_size=1280):
    """
    既支持从 GDAL 路径读取，也支持从 RAM Numpy 数组切片。
    """
    arr = None

    # === 分支 1: 内存模式 ===
    if isinstance(input_source, np.ndarray):
        full_h, full_w = input_source.shape[:2]
        x, y, w, h = int(x_off), int(y_off), int(w_raw), int(h_raw)

        # 边界检查
        x = max(0, min(x, full_w))
        y = max(0, min(y, full_h))
        w = min(w, full_w - x)
        h = min(h, full_h - y)

        if w <= 0 or h <= 0: return None, 1.0

        # 切片
        crop = input_source[y:y + h, x:x + w]

        # 缩放
        scale = target_size / max(w, h)
        tw, th = int(w * scale), int(h * scale)
        tw, th = (tw // 14) * 14, (th // 14) * 14
        if tw == 0: tw = 14
        if th == 0: th = 14

        try:
            arr = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        except Exception as e:
            return None, 1.0

    # === 分支 2: 硬盘模式 (GDAL) ===
    else:
        ds = gdal.Open(input_source)
        if ds is None: return None, 1.0

        scale = target_size / max(w_raw, h_raw)
        tw, th = int(w_raw * scale), int(h_raw * scale)
        tw, th = (tw // 14) * 14, (th // 14) * 14
        if tw == 0: tw = 14
        if th == 0: th = 14

        try:
            arr = ds.GetRasterBand(1).ReadAsArray(
                int(x_off), int(y_off), int(w_raw), int(h_raw),
                buf_xsize=tw, buf_ysize=th,
                resample_alg=gdal.GRA_Bilinear
            )
        except Exception as e:
            print(f"[Hierarchical Read Error] {e}")
            return None, 1.0
        finally:
            ds = None

    if arr is None: return None, 1.0

    # 归一化逻辑
    arr = np.nan_to_num(arr)
    # 转换为 float 以便计算统计量，避免 uint8 溢出
    arr_f = arr.astype(np.float32)
    p1 = np.percentile(arr_f, 1)
    p99 = np.percentile(arr_f, 99)

    if p99 - p1 > 1e-3:
        arr_norm = np.clip((arr_f - p1) / (p99 - p1) * 255, 0, 255).astype(np.uint8)
    else:
        arr_norm = arr.astype(np.uint8)

    return arr_norm, scale


def run_unified_coarse_registration(
    model, img_A_input, type_A, img_B_input, type_B, output_path, device,
    COARSE_WARP_METHOD, *, img_a_path, img_b_path, runtime_config, runtime_device,
):
    """
    img_A_input, img_B_input: 可以是 Numpy 数组(RAM) 也可以是 路径字符串(DISK)。
    output_path: 生成的中间图物理路径。
    """
    print(f"\n[Coarse] Running Hierarchical Coarse Registration (Phase 1)...")

    # 1. 获取尺寸 (适配 Array 和 Path)
    if isinstance(img_A_input, np.ndarray):
        H_A, W_A = img_A_input.shape[:2]
    else:
        ds_A = gdal.Open(img_A_input);
        W_A, H_A = ds_A.RasterXSize, ds_A.RasterYSize;
        ds_A = None

    if isinstance(img_B_input, np.ndarray):
        H_B, W_B = img_B_input.shape[:2]
    else:
        ds_B = gdal.Open(img_B_input);
        W_B, H_B = ds_B.RasterXSize, ds_B.RasterYSize;
        ds_B = None

    # 定义分层
    GRID_LEVELS = [(1, 1), (2, 2), (3, 3), (4, 4)]
    TARGET_SIZE = 1280

    all_pts0 = []
    all_pts1 = []
    total_chunks = sum([r * c for r, c in GRID_LEVELS])
    print(f"[Coarse] Hierarchy: {GRID_LEVELS}, Total chunks: {total_chunks}")

    pbar = tqdm(total=total_chunks, desc="Coarse Layers")

    # 2. 匹配循环 (传入 img_A_input/img_B_input，get_normalized_thumb 会自动处理是否为内存)
    for (rows, cols) in GRID_LEVELS:
        step_w_A, step_h_A = W_A / cols, H_A / rows
        step_w_B, step_h_B = W_B / cols, H_B / rows

        for r in range(rows):
            for c in range(cols):
                off_x_A, off_y_A = c * step_w_A, r * step_h_A
                off_x_B, off_y_B = c * step_w_B, r * step_h_B

                # 支持 RAM 加速
                thumb_A, scale_A = get_normalized_thumb(img_A_input, off_x_A, off_y_A, step_w_A, step_h_A, TARGET_SIZE)
                thumb_B, scale_B = get_normalized_thumb(img_B_input, off_x_B, off_y_B, step_w_B, step_h_B, TARGET_SIZE)

                if thumb_A is None or thumb_B is None:
                    pbar.update(1);
                    continue

                h0, w0 = thumb_A.shape[:2]
                h1, w1 = thumb_B.shape[:2]

                # 1. 计算两图的包围盒最大尺寸，并严格向上对齐到 14 的倍数
                max_h = ((max(h0, h1) + 13) // 14) * 14
                max_w = ((max(w0, w1) + 13) // 14) * 14

                # 2. 右侧和下方补零（保证左上角原点不变，不影响后续坐标系转换）
                thumb_A_pad = cv2.copyMakeBorder(thumb_A, 0, max_h - h0, 0, max_w - w0, cv2.BORDER_CONSTANT, value=0)
                thumb_B_pad = cv2.copyMakeBorder(thumb_B, 0, max_h - h1, 0, max_w - w1, cv2.BORDER_CONSTANT, value=0)

                # 3. 转换 Tensor 喂给网络
                inp0 = torch.from_numpy(thumb_A_pad).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0
                inp1 = torch.from_numpy(thumb_B_pad).float().unsqueeze(0).unsqueeze(0).to(device) / 255.0

                with torch.no_grad():
                    batch = {'image0': inp0, 'image1': inp1}
                    # Always call the adapter, including under DataParallel.
                    # The raw matcher may expose mconf, mconf_f, or no model
                    # confidence at all; the adapter owns that translation.
                    preds = model(batch)

                mkpts0 = preds['mkpts0_f'].detach().cpu().numpy()
                mkpts1 = preds['mkpts1_f'].detach().cpu().numpy()
                model_conf = preds['model_conf'].detach().cpu().numpy().reshape(-1)
                model_conf_valid = (
                    preds['model_conf_valid'].detach().cpu().numpy().reshape(-1)
                )

                # ==========================================
                # 剔除掉落入补齐黑边区域的无效匹配点
                # ==========================================
                valid_box = (mkpts0[:, 0] < w0) & (mkpts0[:, 1] < h0) & (mkpts1[:, 0] < w1) & (mkpts1[:, 1] < h1)

                # 结合原有的置信度阈值进行联合过滤
                # Missing confidence must not be treated as either zero or one.
                # Let those matches reach the geometric coarse filter; when the
                # model provides confidence, retain the historical 0.4 gate.
                valid_confidence = (~model_conf_valid) | (model_conf > 0.4)
                valid = valid_confidence & valid_box
                kpts0_local = mkpts0[valid]
                kpts1_local = mkpts1[valid]

                if len(kpts0_local) > 0:
                    kpts0_global = kpts0_local / scale_A + np.array([off_x_A, off_y_A])
                    kpts1_global = kpts1_local / scale_B + np.array([off_x_B, off_y_B])
                    all_pts0.append(kpts0_global)
                    all_pts1.append(kpts1_global)

                pbar.update(1)
    pbar.close()

    # 3. 聚合筛选
    if not all_pts0:
        print("[Error] No coarse matches found.")
        return False

    pts0_full = np.concatenate(all_pts0, axis=0)
    pts1_full = np.concatenate(all_pts1, axis=0)

    print(f"[Coarse] Aggregated raw points: {len(pts0_full)}")

    ratio_w = W_A / W_B if W_A > W_B else W_B / W_A
    ratio_h = H_A / H_B if H_A > H_B else H_B / H_A
    scale_ratio = max(ratio_w, ratio_h)

    dynamic_thresh = max(30.0, min(30.0 * scale_ratio, 3000.0))
    print(f"[Coarse] Dynamic RANSAC Threshold: {dynamic_thresh:.2f} px")

    # 使用自适应阈值的 RANSAC 筛选
    H_temp, mask = cv2.findHomography(pts1_full, pts0_full, cv2.RANSAC, dynamic_thresh)
    if H_temp is not None and mask is not None and np.all(np.isfinite(H_temp)):
        mask = mask.ravel().astype(bool)
        pts0_clean = pts0_full[mask]
        pts1_clean = pts1_full[mask]
        print(f"[Coarse] RANSAC kept: {len(pts0_clean)} points")
    else:
        print("[Coarse Warning] RANSAC failed; abandoning coarse warp and using direct fine matching.")
        return False

    minimum_controls = minimum_coarse_controls(COARSE_WARP_METHOD)
    if len(pts0_clean) < minimum_controls:
        print(
            f"[Coarse Warning] {COARSE_WARP_METHOD} requires at least "
            f"{minimum_controls} reliable controls, but only {len(pts0_clean)} remain; "
            "using direct fine matching."
        )
        return False

    # 保存粗匹配点 (用于驱动 Warp)
    coarse_matches_file = output_path.replace(".tif", "_coarse_matches.npz")
    np.savez(coarse_matches_file, pts_ref=pts0_clean, pts_src=pts1_clean)

    # =======================================================
    # 4. Warp 阶段：必须使用硬盘上的原始 B 路径
    # =======================================================
    print(f"[Coarse] Preparing Warp Source (Preserving Channels)...")

    # 策略：如果 img_B_input 是字符串，它就是源路径；
    # 如果 img_B_input 是数组，我们需要使用全局配置的 IMG_B_PATH 作为物理源。
    source_path_for_warp = img_b_path
    ref_path_for_warp = img_a_path

    if isinstance(img_B_input, str): source_path_for_warp = img_B_input
    if isinstance(img_A_input, str): ref_path_for_warp = img_A_input

    print(f"[Coarse] Warping physical file: {source_path_for_warp} -> {output_path}")

    success = False
    try:
        print(f"[Coarse] Warping full image to intermediate: {output_path}")
        # 粗配准中间结果统一使用 internal mask 表达画布外无效区域。
        # 不制造数值型 NoData，避免合法源像素 0 被 GDAL 改成 1；显式覆盖
        # 还能隔离最终产品可能配置的 WARP_OUTPUT_NODATA 策略。
        coarse_runtime_config = runtime_config.with_overrides(
            WARP_OUTPUT_NODATA=None,
        )
        warp_module.main_warp_process(
            matches_file=coarse_matches_file,
            img_src_path=source_path_for_warp,
            img_ref=ref_path_for_warp,  # <--- 直接传 Ref 的物理路径
            output_path=output_path,
            target_points=10000,
            adaptive_sampling=False,
            warp_method=COARSE_WARP_METHOD,
            # 传 None 也没事，因为 img_ref 是路径，warper 会自己读
            ref_gt=None,
            ref_proj=None,
            runtime_config=coarse_runtime_config,
            runtime_device=runtime_device,
        )
        if os.path.exists(output_path):
            # 检查一下生成的波段数
            ds_check = gdal.Open(output_path)
            if ds_check:
                print(f"[Coarse] Intermediate generated. Bands: {ds_check.RasterCount}")
                ds_check = None
            success = True

    except Exception as e:
        print(f"[Coarse Error] Warp failed: {e}")
        success = False

    if os.path.exists(coarse_matches_file): os.remove(coarse_matches_file)
    return success
