import numpy as np
from osgeo import gdal

from multi_model_registration.matching.candidates import build_candidate_windows


def geo2pixel(geo_x, geo_y, inv_gt):
    px = inv_gt[0] + geo_x * inv_gt[1] + geo_y * inv_gt[2]
    py = inv_gt[3] + geo_x * inv_gt[4] + geo_y * inv_gt[5]
    return int(round(px)), int(round(py))


def pixel2geo(px, py, gt):
    geo_x = gt[0] + px * gt[1] + py * gt[2]
    geo_y = gt[3] + px * gt[4] + py * gt[5]
    return geo_x, geo_y


def generate_tile_tasks(dataset):
    active_config = dataset.runtime_config
    overlap_ratio = float(dataset.overlap)

    # 基础步长
    base_stride = int(dataset.tile_size * (1 - overlap_ratio))

    # 根据 A 的缩放因子动态调整步长
    # 如果是 4x 模式，步长也变成 4倍，这样瓦片数量就会变成原来的 1/16
    # dataset.rf0 就是当前层级的缩放倍率 (如 4.0, 2.0)
    current_stride = int(base_stride * dataset.rf0)

    stride = max(1, current_stride)

    tasks = []
    task_parent_ids = []
    task_candidate_ids = []
    task_candidate_priors = []
    parent_count = 0
    skip_count = 0

    read_w_A = max(1, int(float(dataset.tile_size) * float(dataset.rf0)))
    read_w_B = max(1, int(float(dataset.tile_size) * float(dataset.rf1)))

    def get_b_window_origin(x_A, y_A):
        """预计算 B 窗口左上角，统一生成 [y_A, x_A, y_B, x_B] 任务。"""
        if dataset.is_geo_mode:
            center_x_A = float(x_A) + float(read_w_A) / 2.0
            center_y_A = float(y_A) + float(read_w_A) / 2.0
            geo_x_A, geo_y_A = dataset._pixel2geo(
                center_x_A, center_y_A, dataset.gt_A
            )
            geo_x_B, geo_y_B = dataset._transform_A_geo_to_B(geo_x_A, geo_y_A)
            center_x_B, center_y_B = dataset._geo2pixel(
                geo_x_B, geo_y_B, dataset.inv_gt_B
            )
        else:
            # 保留旧像素模式的中心语义，只把计算从每个 batch 前移到任务生成阶段。
            center_x_A = float(x_A) + float(dataset.tile_size) / 2.0
            center_y_A = float(y_A) + float(dataset.tile_size) / 2.0
            center_x_B = center_x_A * float(dataset.w_B) / float(max(1, dataset.w_A))
            center_y_B = center_y_A * float(dataset.h_B) / float(max(1, dataset.h_A))

        x_B = int(float(center_x_B) - float(read_w_B) / 2.0)
        y_B = int(float(center_y_B) - float(read_w_B) / 2.0)
        return x_B, y_B, center_x_A, center_y_A

    def finalize(result):
        dataset.task_parent_ids_np = np.asarray(task_parent_ids, dtype=np.int64)
        dataset.task_candidate_ids_np = np.asarray(task_candidate_ids, dtype=np.int32)
        dataset.task_candidate_priors_np = np.asarray(
            task_candidate_priors, dtype=np.float32
        )
        dataset.parent_tile_count = int(parent_count)
        return result

    def append_task(x_A, y_A):
        nonlocal parent_count
        x_B, y_B, center_x_A, center_y_A = get_b_window_origin(x_A, y_A)
        configured_mode = active_config.get("MATCHER_B_CANDIDATE_MODE", "single")
        candidate_field = getattr(dataset, "candidate_field", None)
        center_dx = center_dy = 0.0
        uncertainty_floor_raw = float(
            active_config.get("MATCHER_B_CANDIDATE_UNCERTAINTY_FLOOR_PX", 0.0)
        ) * float(dataset.rf1)
        uncertainty_raw = uncertainty_floor_raw
        # adaptive 的第一层仍按历史单窗口提取稀疏锚点；有锚点场后才扩展。
        effective_mode = configured_mode
        if str(configured_mode).strip().lower() == "adaptive":
            if candidate_field is None:
                effective_mode = "single"
            else:
                center_dx, center_dy, field_uncertainty = candidate_field.predict(
                    center_x_A, center_y_A
                )
                uncertainty_raw = max(float(field_uncertainty), uncertainty_floor_raw)
        candidate_windows = build_candidate_windows(
            mode=effective_mode,
            resize_factor_b=dataset.rf1,
            max_candidates=active_config.get("MATCHER_B_CANDIDATE_MAX", 5),
            radius_px=active_config.get("MATCHER_B_CANDIDATE_RADIUS_PX", 96.0),
            uncertainty_px=uncertainty_raw / max(float(dataset.rf1), 1e-6),
            low_uncertainty_px=active_config.get(
                "MATCHER_B_CANDIDATE_LOW_UNCERTAINTY_PX", 24.0
            ),
            high_uncertainty_px=active_config.get(
                "MATCHER_B_CANDIDATE_HIGH_UNCERTAINTY_PX", 96.0
            ),
            center_dx=center_dx,
            center_dy=center_dy,
        )
        parent_id = parent_count
        parent_count += 1
        for candidate in candidate_windows:
            tasks.append(
                (
                    int(y_A),
                    int(x_A),
                    int(y_B + candidate.dy),
                    int(x_B + candidate.dx),
                )
            )
            task_parent_ids.append(parent_id)
            task_candidate_ids.append(candidate.candidate_id)
            task_candidate_priors.append(candidate.prior)

    if dataset.is_geo_mode:
        # === 地理求交集模式 ===
        def get_corners(w, h, gt):
            return [
                dataset._pixel2geo(0, 0, gt),
                dataset._pixel2geo(w, 0, gt),
                dataset._pixel2geo(w, h, gt),
                dataset._pixel2geo(0, h, gt),
            ]

        def get_bbox_from_corners(corners):
            xs = [p[0] for p in corners]
            ys = [p[1] for p in corners]
            return min(xs), max(ys), max(xs), min(ys)

        corners_A = get_corners(dataset.w_A, dataset.h_A, dataset.gt_A)
        corners_B_native = get_corners(dataset.w_B, dataset.h_B, dataset.gt_B)
        # 交集运算必须在同一 CRS 中完成。这里统一把 B footprint 转到 A CRS；
        # 同 CRS 时 transform 为 None，方法内部走零开销的恒等 fast path。
        corners_B = [
            dataset._transform_B_geo_to_A(x, y)
            for x, y in corners_B_native
        ]
        min_xA, max_yA, max_xA, min_yA = get_bbox_from_corners(corners_A)
        min_xB, max_yB, max_xB, min_yB = get_bbox_from_corners(corners_B)

        # 2. 求交集矩形
        try:
            from shapely.geometry import Polygon
        except ImportError:
            # 仅在 Shapely 未安装时使用 bbox；运行时拓扑错误不能伪装成正常结果。
            inter_min_x = max(min_xA, min_xB)
            inter_max_y = min(max_yA, max_yB)
            inter_max_x = min(max_xA, max_xB)
            inter_min_y = max(min_yA, min_yB)
        else:
            poly_A = Polygon(corners_A)
            poly_B = Polygon(corners_B)
            if not poly_A.is_valid or not poly_B.is_valid:
                try:
                    from shapely.validation import make_valid

                    poly_A = make_valid(poly_A)
                    poly_B = make_valid(poly_B)
                except ImportError:
                    # Shapely < 2.0 的标准拓扑修复方式。
                    poly_A = poly_A.buffer(0)
                    poly_B = poly_B.buffer(0)
            try:
                inter_poly = poly_A.intersection(poly_B)
            except Exception as exc:
                raise RuntimeError(
                    "Shapely failed while intersecting A/B footprints after geometry repair"
                ) from exc
            if inter_poly.is_empty:
                print("[Dataset Error] No geographic intersection between images!")
                return finalize([])
            inter_min_x, inter_min_y, inter_max_x, inter_max_y = inter_poly.bounds

        # 检查是否有交集
        if inter_min_x >= inter_max_x or inter_min_y >= inter_max_y:
            print("[Dataset Error] No geographic intersection between images!")
            return finalize([])

        print(
            f"[Dataset] Intersection GeoBox: X[{inter_min_x:.2f}, {inter_max_x:.2f}] Y[{inter_min_y:.2f}, {inter_max_y:.2f}]")

        # 3. 将交集转回 A 的像素范围
        # 确保坐标正序
        inter_geo_corners = [
            (inter_min_x, inter_max_y),
            (inter_max_x, inter_max_y),
            (inter_max_x, inter_min_y),
            (inter_min_x, inter_min_y),
        ]
        pix_corners_A = [
            geo2pixel(x, y, dataset.inv_gt_A)
            for x, y in inter_geo_corners
        ]

        xs = [p[0] for p in pix_corners_A]
        ys = [p[1] for p in pix_corners_A]
        x_start, x_end = int(np.floor(min(xs))), int(np.ceil(max(xs)))
        y_start, y_end = int(np.floor(min(ys))), int(np.ceil(max(ys)))

        # 边界修正
        x_start = max(0, x_start)
        x_end = min(dataset.w_A, x_end)
        y_start = max(0, y_start)
        y_end = min(dataset.h_A, y_end)

        print(f"[Dataset] Valid Pixel ROI on A: X[{x_start}:{x_end}], Y[{y_start}:{y_end}]")

        # 4. 只在 A 的有效区域内生成任务
        for y in range(y_start, y_end, stride):
            for x in range(x_start, x_end, stride):
                # 掩膜检查 (Mask 是基于 A 全图的)
                if dataset.mask is not None:
                    cy, cx = min(y + dataset.tile_size // 2, dataset.h_A - 1), min(x + dataset.tile_size // 2, dataset.w_A - 1)
                    if dataset.mask[cy, cx] == 0:
                        skip_count += 1  # 增加跳过计数
                        continue
                append_task(x, y)

    else:
        # === 全图扫描 ===
        y_grid = range(0, dataset.h_A, stride)
        x_grid = range(0, dataset.w_A, stride)
        for y in y_grid:
            for x in x_grid:
                if dataset.mask is not None:
                    cy, cx = min(y + dataset.tile_size // 2, dataset.h_A - 1), min(x + dataset.tile_size // 2, dataset.w_A - 1)
                    if dataset.mask[cy, cx] == 0:
                        skip_count += 1  # 增加跳过计数
                        continue
                append_task(x, y)

    # 在返回结果前打印掩膜过滤信息
    if dataset.mask is not None:
        print(f"[Dataset] Mask active. Skipped {skip_count} tiles. Active tasks: {len(tasks)}")

    if len(tasks) > parent_count:
        print(
            f"[Dataset] B-candidate mode active: parents={parent_count}, "
            f"inference tasks={len(tasks)}, average K={len(tasks) / max(parent_count, 1):.2f}"
        )
    print(f"[Dataset] Generated {len(tasks)} tiles.")
    return finalize(tasks)
