import numpy as np
from osgeo import gdal
from torch.utils.data import Dataset

from multi_model_registration.common.geospatial import (
    create_coordinate_transformation,
    transform_point,
)
from multi_model_registration.io.fast_tile_batch_loader import make_tile_batch, register_fast_tile_batch_collate, preload_native
from multi_model_registration.io.tile_tasks import generate_tile_tasks, geo2pixel, pixel2geo
from multi_model_registration.pipeline.runtime_config import RuntimeConfig


register_fast_tile_batch_collate()


def _normalize_crs_policy(policy):
    """读取并规范化匹配阶段的 CRS 处理策略。"""
    if policy is None:
        policy = "transform"
    normalized = str(policy).strip().lower()
    if normalized not in {"transform", "assume_same", "pixel"}:
        raise ValueError(
            "MATCHER_CRS_POLICY must be transform/assume_same/pixel, "
            f"got {policy!r}"
        )
    return normalized


def _clean_projection(projection):
    if projection is None or not str(projection).strip():
        return None
    return str(projection)


def global_worker_init_fn(worker_id):
    """
    DataLoader 的初始化函数，必须是全局函数以支持 spawn 模式的序列化
    """
    # 让不同 worker 的随机数种子不同，防止数据增强重复
    np.random.seed(np.random.get_state()[1][0] + worker_id)
    # 在子进程中限制 GDAL 线程数，防止 CPU 争抢
    gdal.SetConfigOption("GDAL_NUM_THREADS", "1")


# ========================================================
# 统一数据集 (支持 Geo-Aligned Grid + 实时归一化 + 动态分辨率对齐)
# ========================================================
class TileDataset(Dataset):
    def __init__(self, source0, source1, tile_size, mask=None,
                 resize_factor0=1.0, resize_factor1=1.0,
                 gt_0=None, gt_1=None, proj_0=None, proj_1=None,
                 norm_stats0=None, norm_stats1=None, crs_policy=None,
                 candidate_field=None, source_mask0=None, source_mask1=None,
                 runtime_config=None):
        if runtime_config is None:
            raise ValueError("TileDataset requires an explicit RuntimeConfig")
        self.runtime_config = RuntimeConfig.from_source(runtime_config)
        self.source0 = source0
        self.source1 = source1
        self.source_mask0 = self._validate_ram_source_mask(
            source0, source_mask0, "A"
        )
        self.source_mask1 = self._validate_ram_source_mask(
            source1, source_mask1, "B"
        )
        self.tile_size = tile_size
        self.mask = mask
        self.rf0 = resize_factor0
        self.rf1 = resize_factor1
        self.candidate_field = candidate_field
        self.is_geo_mode = False
        self.crs_policy = _normalize_crs_policy(
            crs_policy
            if crs_policy is not None
            else self.runtime_config.get("MATCHER_CRS_POLICY", "transform")
        )
        self.overlap = float(self.runtime_config.get("OVERLAP", 0.25))
        self.fast_tile_batch_mode = self.runtime_config.get("FAST_TILE_BATCH_MODE", "auto")
        self.fast_tile_min_coverage = float(
            self.runtime_config.get("FAST_TILE_MIN_COVERAGE", 0.05)
        )
        self.fast_tile_min_std = float(
            self.runtime_config.get("FAST_TILE_MIN_STD", 2.0)
        )
        self.inference_workers = int(self.runtime_config.get("INFERENCE_WORKERS", 0))
        self.fast_tile_total_thread_budget = int(
            self.runtime_config.get("FAST_TILE_TOTAL_THREAD_BUDGET", 32)
        )
        self.fast_tile_threads_per_worker = int(
            self.runtime_config.get("FAST_TILE_BATCH_THREADS_PER_WORKER", 0)
        )
        self.proj_A = _clean_projection(proj_0)
        self.proj_B = _clean_projection(proj_1)
        self.transform_A_to_B = None
        self.transform_B_to_A = None
        self.crs_same = False

        # === 明确数据源状态 ===
        # 1. 检查 Source 0
        if isinstance(self.source0, np.ndarray):
            # RAM 模式：read_geotiff_standardized 保证了这是 uint8 且已拉伸好
            self.stats0 = None
            self.is_ram0 = True
        else:
            # DISK 模式：可能是高动态范围，需要 stats
            self.stats0 = norm_stats0
            self.is_ram0 = False

        # 2. 检查 Source 1
        if isinstance(self.source1, np.ndarray):
            self.stats1 = None
            self.is_ram1 = True
        else:
            self.stats1 = norm_stats1
            self.is_ram1 = False

        if self.source_mask0 is not None and not self.is_ram0:
            raise ValueError("source_mask0 is only valid for a RAM source")
        if self.source_mask1 is not None and not self.is_ram1:
            raise ValueError("source_mask1 is only valid for a RAM source")

        # --- 处理 GeoTransform ---
        # A
        if gt_0 is not None:
            self.gt_A = gt_0
            if self.is_ram0:
                self.h_A, self.w_A = self.source0.shape[:2]
            else:
                ds = gdal.Open(self.source0)
                if ds is None:
                    raise RuntimeError(f"Cannot open source A: {self.source0}")
                self.w_A, self.h_A = ds.RasterXSize, ds.RasterYSize
                if self.proj_A is None:
                    self.proj_A = _clean_projection(ds.GetProjection())
                ds = None
        elif not self.is_ram0:
            ds_a = gdal.Open(self.source0)
            if ds_a is None:
                raise RuntimeError(f"Cannot open source A: {self.source0}")
            self.w_A, self.h_A = ds_a.RasterXSize, ds_a.RasterYSize
            self.gt_A = ds_a.GetGeoTransform()
            if self.proj_A is None:
                self.proj_A = _clean_projection(ds_a.GetProjection())
            ds_a = None
        else:
            self.gt_A = None
            self.h_A, self.w_A = self.source0.shape[:2]

        # B
        if gt_1 is not None:
            self.gt_B = gt_1
            if self.is_ram1:
                self.h_B, self.w_B = self.source1.shape[:2]
            else:
                ds = gdal.Open(self.source1)
                if ds is None:
                    raise RuntimeError(f"Cannot open source B: {self.source1}")
                self.w_B, self.h_B = ds.RasterXSize, ds.RasterYSize
                if self.proj_B is None:
                    self.proj_B = _clean_projection(ds.GetProjection())
                ds = None
        elif not self.is_ram1:
            ds_b = gdal.Open(self.source1)
            if ds_b is None:
                raise RuntimeError(f"Cannot open source B: {self.source1}")
            self.w_B, self.h_B = ds_b.RasterXSize, ds_b.RasterYSize
            self.gt_B = ds_b.GetGeoTransform()
            if self.proj_B is None:
                self.proj_B = _clean_projection(ds_b.GetProjection())
            ds_b = None
        else:
            self.gt_B = None
            self.h_B, self.w_B = self.source1.shape[:2]

        # Geo Mode 判定。transform/auto 模式拒绝只在一侧存在地理参考，避免静默
        # 退化为错误的像素比例映射。
        has_gt_A = self.gt_A is not None
        has_gt_B = self.gt_B is not None
        if has_gt_A != has_gt_B and self.crs_policy not in {"assume_same", "pixel"}:
            raise ValueError(
                "GeoTransform is present on only one image; CRS-aware matching "
                "requires georeferencing on both A and B"
            )

        if has_gt_A and has_gt_B and self.crs_policy != "pixel":
            self.is_geo_mode = True
            self.inv_gt_A = gdal.InvGeoTransform(self.gt_A)
            self.inv_gt_B = gdal.InvGeoTransform(self.gt_B)
            if self.inv_gt_A is None or self.inv_gt_B is None:
                raise ValueError("GeoTransform of A or B is not invertible")

            missing_A = self.proj_A is None
            missing_B = self.proj_B is None
            if self.crs_policy == "transform":
                if missing_A or missing_B:
                    missing = []
                    if missing_A:
                        missing.append("A")
                    if missing_B:
                        missing.append("B")
                    raise ValueError(
                        "MATCHER_CRS_POLICY='transform' requires valid CRS on both "
                        f"images; missing CRS: {', '.join(missing)}"
                    )
            if self.crs_policy == "assume_same" or (missing_A and missing_B):
                self.crs_same = True
            else:
                try:
                    self.transform_A_to_B = create_coordinate_transformation(
                        self.proj_A, self.proj_B
                    )
                    self.transform_B_to_A = create_coordinate_transformation(
                        self.proj_B, self.proj_A
                    )
                except ValueError as exc:
                    raise ValueError(
                        "Cannot initialize CRS-aware tile mapping for A/B: "
                        f"{exc}"
                    ) from exc
                self.crs_same = self.transform_A_to_B is None

            crs_mode = "same-CRS fast path" if self.crs_same else "A<->B transform"
            print(
                f"[Dataset] Geo-Mode Active ({crs_mode}, policy={self.crs_policy}). "
                f"Ref: {self.gt_A}, Mov: {self.gt_B}"
            )
        else:
            self.inv_gt_A = None
            self.inv_gt_B = None
            print(f"[Dataset] Array Mode (Pixel alignment).")

        self.tasks = self._generate_tasks()
        # 固定四列契约：[y_A, x_A, y_B, x_B]。即使没有任务也保持 (0, 4)，
        # 便于 Python fallback 和 native context 使用同一个内存布局。
        self.tasks_np = np.asarray(self.tasks, dtype=np.int64).reshape((-1, 4))
        # 在主进程中预编译/加载一次 native helper，避免 DataLoader worker 首个 batch
        # 同时触发编译；worker 里只复用缓存 .so。auto 模式下 native 不可用会回退 Python。
        native_helper = preload_native(self.fast_tile_batch_mode)
        if native_helper is not None:
            print(
                f"[Dataset] Fast C++ batch maker enabled. "
                f"RAM(A/B)=({self.is_ram0}/{self.is_ram1}), tasks={len(self.tasks_np)}"
            )
        else:
            print(
                f"[Dataset] Fast batch maker: Python fallback. "
                f"RAM(A/B)=({self.is_ram0}/{self.is_ram1}), tasks={len(self.tasks_np)}"
            )


    @staticmethod
    def _validate_ram_source_mask(source, source_mask, label):
        """验证独立 RAM 有效性数组，不复制满足契约的输入。"""
        if source_mask is None:
            return None
        if not isinstance(source, np.ndarray):
            raise ValueError(
                f"RAM source mask {label} requires an ndarray image source"
            )
        mask = np.asarray(source_mask)
        if mask.ndim != 2:
            raise ValueError(
                f"RAM source mask {label} must be 2D, got shape={mask.shape}"
            )
        if tuple(mask.shape) != tuple(source.shape[:2]):
            raise ValueError(
                f"RAM source/mask {label} shape mismatch: "
                f"{source.shape[:2]} != {mask.shape}"
            )
        if mask.dtype not in (np.dtype(np.uint8), np.dtype(np.bool_)):
            raise TypeError(
                f"RAM source mask {label} must be uint8 or bool, got {mask.dtype}"
            )
        if mask.strides[1] != mask.dtype.itemsize:
            raise ValueError(
                f"RAM source mask {label} must have contiguous pixel stride"
            )
        return mask

    def _geo2pixel(self, geo_x, geo_y, inv_gt):
        return geo2pixel(geo_x, geo_y, inv_gt)

    def _pixel2geo(self, px, py, gt):
        return pixel2geo(px, py, gt)

    def _transform_A_geo_to_B(self, geo_x, geo_y):
        return transform_point(self.transform_A_to_B, geo_x, geo_y)

    def _transform_B_geo_to_A(self, geo_x, geo_y):
        return transform_point(self.transform_B_to_A, geo_x, geo_y)

    def map_A_pixels_to_B(self, points):
        """计算无局部残差时 A 像素在 B 中的基准位置。"""

        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        mapped = np.empty_like(points)
        if self.is_geo_mode:
            for index, (x_A, y_A) in enumerate(points):
                geo_x_A, geo_y_A = self._pixel2geo(x_A, y_A, self.gt_A)
                geo_x_B, geo_y_B = self._transform_A_geo_to_B(geo_x_A, geo_y_A)
                mapped[index] = self._geo2pixel(geo_x_B, geo_y_B, self.inv_gt_B)
        else:
            mapped[:, 0] = points[:, 0] * float(self.w_B) / float(max(1, self.w_A))
            mapped[:, 1] = points[:, 1] * float(self.h_B) / float(max(1, self.h_A))
        return mapped

    def _generate_tasks(self):
        return generate_tile_tasks(self)


    def __len__(self):
        return len(self.tasks)

    def __getstate__(self):
        """DataLoader spawn 时不序列化 OSR 句柄；B 坐标已经固化在四列任务中。"""
        state = self.__dict__.copy()
        state["transform_A_to_B"] = None
        state["transform_B_to_A"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.is_geo_mode and not self.crs_same:
            # 保持对象方法在 worker 中仍然语义完整；每个 worker 只重建一次句柄。
            self.transform_A_to_B = create_coordinate_transformation(
                self.proj_A, self.proj_B
            )
            self.transform_B_to_A = create_coordinate_transformation(
                self.proj_B, self.proj_A
            )

    def __getitems__(self, indices):
        """
        PyTorch MapDataset fast path: DataLoader 在 auto-collation 模式下会把一个 batch 的
        indices 一次性传进来。这里直接交给 C++ batch maker，避免逐瓦片 Python __getitem__、
        torch.from_numpy 和 default_collate 的重复开销。
        """
        return [make_tile_batch(self, indices)]

    def __getitem__(self, idx):
        """
        单样本访问只作为非 auto-collation 路径使用；仍然走同一个 C++ batch maker，
        不保留旧的 Python 裁剪/resize/tensor 分支。
        """
        return make_tile_batch(self, [idx]).sample_tuple(0)
