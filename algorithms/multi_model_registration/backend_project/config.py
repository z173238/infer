"""
配置按修改频率分层：
    第一层：随任务数据、模型或机器设备变化最可能修改的参数。
    第二层：效果、速度或输出要求变化时才调整的参数。
    第三层：后端实现、数值稳定性和安全校验等高级参数。
    第四层：目录与进程环境初始化，通常不需要修改。

每层内部继续按输入输出、匹配、Warp、评估和性能等功能模块分类。
"""

import os

from osgeo import gdal
from multi_model_registration.common.image_types import ImgType


# ==============================================================================
# 第一层：任务与机器配置（更换数据、模型或设备时优先检查）
# ==============================================================================

# --- 1.1 输入与输出 -----------------------------------------------------------
# A 为参考影像，B 为待配准影像；AUTO 会根据影像内容自动判断类型。
TYPE_A = ImgType.AUTO
TYPE_B = ImgType.AUTO
IMG_A_PATH = r"reference"
IMG_B_PATH = r"moving"

# 可选：与影像联动配准的矢量文件；空字符串表示跳过矢量配准。
SHP_PATH = r""

# 所有结果的根目录。下列派生文件名通常无需单独修改。
OUTPUT_DIR = "dataoutput_engineering_sensitive_final_pyramid"
MATCHES_FILE = os.path.join(OUTPUT_DIR, "matches_global.npz")
VIS_FILE = os.path.join(OUTPUT_DIR, "vis_check.jpg")
TILE_DEBUG_DIR = os.path.join(OUTPUT_DIR, "tile_debug_images")
RESULT_TIF_PATH = os.path.join(OUTPUT_DIR, "output_" + os.path.basename(IMG_B_PATH))
INTERMEDIATE_TIF_PATH = os.path.join(
    OUTPUT_DIR,
    "temp_coarse_rectified_" + os.path.basename(IMG_B_PATH),
)

# --- 1.2 匹配模型 -------------------------------------------------------------
# 可选：matchanything_roma / loftr_ir / xoftr / sfoc_fastncc /
# generic_auto_confidence。最后一项用于未知或不提供置信度的适配器，
# 会自动回退到双侧结构评分。
MATCHER_PROFILE = "matchanything_roma"

# --- 1.3 流程开关 -------------------------------------------------------------
# True：磁盘模式，随用随读，适合小内存或超大影像；
# False：RAM 模式，启动时预加载整图，通常更快。
LOW_MEMORY_MODE = False

# 是否先做粗配准偏移修正。两图覆盖范围和轮廓差异不大时通常关闭。
ENABLE_COARSE_OFFSET = False

# 是否仅在两图地理重叠区域生成 tile，通常可显著减少推理量。
ENABLE_INTERSECTION_MASK = True

# 是否运行配准前后的质量评估。评估耗时较高，但会输出改进效果。
ENABLE_EVALUATION = True

# True：只生成匹配点和可视化图，跳过 Warp、后评估及矢量处理。
ONLY_GENERATE_MATCHES = False

# True：只保留最终输出并清理中间临时文件。
SAVE_ONLY_ONE = False

# --- 1.4 匹配范围与批量 -------------------------------------------------------
# TILE_SIZE 必须满足模型输入倍数：LoFTR-IR/XoFTR 为 8，
# MatchAnything-ROMA 为 56。
TILE_SIZE = 672

# 每张显卡的 batch size；main.py --batch-size 会覆盖此值。
# Async-thread 每张卡直接使用该值；DataParallel 总 batch 为该值乘以显卡数。
BATCH_SIZE = 32

# tile 重叠率。粗配准开启时使用较小重叠，否则提高重叠以增强覆盖。
OVERLAP = 0.25 if ENABLE_COARSE_OFFSET else 0.35

# 多尺度视场倍率。例如 1.5 表示读取 1008×1008 后缩放到 672×672，
# 即模型看到约 0.66 倍分辨率；1.0 表示保持原分辨率。
FINE_PYRAMID_SCALES = [4.0, 2.0, 1.5, 1.0]
# FINE_PYRAMID_SCALES = [1.5, 1.0, 0.75, 0.5]

# --- 1.5 Warp 与矢量方向 ------------------------------------------------------
# 精配准方法：TPS / POLY3 / TRI / AFFINE / TRANSLATE。
# TRI 局部精度高且适合大图；POLY3 是速度较快的全局拟合。
WARP_METHOD = "TRI"

# 粗配准阶段的变形方法。
COARSE_WARP_METHOD = "POLY3"

# True：B -> A，将待配准影像 B 及其矢量校正到参考影像 A；
# False：A -> B，将参考侧矢量反向映射到未校正的 B。
WARP_FROM_B_TO_A = True

# AUTO 仅允许 TRI/TPS/AFFINE/TRANSLATE 与栅格方法对应。
# POLY3 没有等价矢量模型，有 SHP 时必须显式选择其他模型并接受差异日志。
VECTOR_TRANSFORM_MODE = "AUTO"

# --- 1.6 GPU 与运行设备 -------------------------------------------------------
# auto：自动选择可用 GPU；cuda：明确要求 NVIDIA CUDA；
# rocm：明确要求 AMD ROCm；cpu：强制 CPU。
DEVICE = "auto"

# None 表示不修改 CUDA_VISIBLE_DEVICES，即使用全部可见 GPU；也可填写 "0,1"。
# Windows + AMD 在当前 PyTorch 无 ROCm/HIP 后端时会自动回退 CPU。
GPU_VISIBLE_DEVICES = None
# GPU_VISIBLE_DEVICES = "0,1,2,3,4,5,6,7"

# None 表示匹配器使用全部可见 GPU；显式列表包含非法 ID 时立即报错。
MATCHER_GPU_IDS = None

# --- 1.7 CPU、内存与 I/O 资源 -------------------------------------------------
# GeoTIFF 读取及部分 CPU 计算的通用线程数。更换机器时按 CPU 核数调整。
IO_WORKERS = os.cpu_count()

# PyTorch DataLoader worker 数；CPU 核数少或共享内存不足时应调低。
INFERENCE_WORKERS = 16

# 每个 DataLoader worker 预取的 batch 数；过大会增加共享内存和 RAM 占用。
MATCHER_DATALOADER_PREFETCH_FACTOR = 2

# True 时程序启动早期占用 GPU，减少读图阶段 GPU 被其他任务抢占的概率。
LOCK_GPU_EARLY = False

# RAM 预加载后端：auto/stripe_direct 使用整宽 stripe 直接读取；
# block_legacy 仅在显式选择时使用旧版分块读取逻辑。
IO_RAM_LOAD_BACKEND = "auto"

# --- 1.8 Warp 机器资源 --------------------------------------------------------
# Warp CPU worker 数与最大在途任务倍数。
WARP_WORKERS = 16
WARP_INFLIGHT_FACTOR = 2

# GTiff 压缩并行度；共享服务器或低核心机器应适当调小。
WARP_GTIFF_THREADS = max(1, os.cpu_count() or 8)

# GDAL 缓存，单位 MiB。当前默认值为 64 GiB；机器内存不足时必须调低。
# 该值仅在当前 Warp 生命周期内生效。
WARP_GDAL_CACHE_MB = 65536

# TRI 输出块边长；降低可减少显存/内存占用，代价是增加调度开销。
WARP_BLOCK_SIZE = 1024

# 每张 GPU 的资源槽与 CUDA stream 数。增加槽位会扩大缓冲及写盘队列压力。
WARP_GPU_SLOTS_PER_DEVICE = 2
WARP_CUDA_STREAMS_PER_DEVICE = 2
WARP_PIN_MEMORY = True
WARP_REUSE_DEVICE_BUFFERS = True


# ==============================================================================
# 第二层：效果与输出调优（质量、速度或产品要求变化时修改）
# ==============================================================================

# --- 2.1 匹配质量与几何过滤 ---------------------------------------------------
# 全局 RANSAC 重投影误差阈值，会与影像尺度因子共同作用。
RANSAC_THRESH = 16.0

# tile 级位移向量一致性约束可减少局部错配，但也会降低控制点数量。
ENABLE_VECTOR_CONSENSUS = True
VECTOR_TOLERANCE = 5.0  # 单位：像素；越小越严格。

# 旧遥感产品可能用 0 表示黑边却未写 NoData。仅确认 0 一定无效时开启。
IMPLICIT_ZERO_NODATA = False

# B 侧候选窗口。single 保持一对一 tile；adaptive 根据不确定度扩展候选。
# 半径与不确定度均使用模型输入像素语义，并随金字塔尺度换算。
MATCHER_B_CANDIDATE_MODE = "single"  # single / adaptive
MATCHER_B_CANDIDATE_MAX = 5
MATCHER_B_CANDIDATE_RADIUS_PX = 96.0
MATCHER_B_CANDIDATE_UNCERTAINTY_FLOOR_PX = 0.0
MATCHER_B_CANDIDATE_LOW_UNCERTAINTY_PX = 24.0
MATCHER_B_CANDIDATE_HIGH_UNCERTAINTY_PX = 96.0
MATCHER_B_CANDIDATE_ANCHOR_MIN = 8
MATCHER_B_CANDIDATE_ANCHOR_MAX = 2048
MATCHER_B_CANDIDATE_ANCHOR_NEIGHBORS = 8
MATCHER_B_CANDIDATE_MIN_INLIERS = 6
MATCHER_B_CANDIDATE_MIN_INLIER_RATIO = 0.10
MATCHER_B_CANDIDATE_MIN_SPATIAL_COVERAGE = 0.01

# transform 在 CRS 不同时显式转换；缺失或非法 CRS 会报错。
# 仅确认两侧坐标数值属于同一 CRS 时使用 assume_same。
MATCHER_CRS_POLICY = "transform"  # transform / assume_same / pixel
MATCHER_GSD_MODE = "meters"  # meters / pixel

# --- 2.2 控制点采样与 Warp 输出 ----------------------------------------------
# True：根据匹配点有效包围盒自适应采样；False：按参考影像全局均匀采样。
WARP_ADAPTIVE_SAMPLING = False

# 匹配阶段目标候选内点数；0 表示自动估计。通常设为 WARP_TARGET_POINTS
# 的 1.5～2 倍，为 Warp 阶段预留筛选余量。
MATCH_FILTER_TARGET = 0

# 非 TRI 方法最终使用的精选控制点数；0 表示自动估计。
# TRI 保留全部通过质量过滤和参考像素去重的可靠控制点，不受此值硬裁剪。
WARP_TARGET_POINTS = 0

# auto：同 CRS、north-up 时保持源 GSD；旋转、剪切或跨 CRS 时使用参考网格。
WARP_OUTPUT_GRID_MODE = "auto"  # auto / source_gsd_in_reference_crs / reference_grid

# None：继承所有波段共同且可表示的源 NoData；数值：显式统一 NoData。
WARP_OUTPUT_NODATA = None

# False：生产兼容模式。源文件中不可由其像素 dtype 表示的 NoData
# 只记录警告并忽略，不中断 Warp，不猜测或钳制成其他值。
#
# True：严格审计模式。任何不可表示、非整数或非法非有限的源 NoData
# 都立即终止 Warp。
#
# 注意：该选项只控制“源文件继承的 NoData 元数据”。
# 用户显式设置的 WARP_OUTPUT_NODATA 始终严格校验。
WARP_STRICT_SOURCE_NODATA = False

# auto 会依据颜色表、整数标识及复数类型选择安全语义和重采样方式。
WARP_RASTER_SEMANTICS = "continuous"  # auto / continuous / categorical / complex / identifier
WARP_RESAMPLING = "bilinear"  # auto / nearest / bilinear / cubic

# --- 2.3 精度评估 -------------------------------------------------------------
# 抽样窗口数；越大越稳定，耗时也越高。
EVAL_SAMPLE_NUM = 256

# 评估窗口物理边长，单位始终为米。投影影像按 GSD 换算到最接近的 2 次幂
# 像素窗口；经纬度影像沿用 1024 px fallback。
EVAL_WINDOW_SIZE = 512

# 评估专用 I/O 并发；GDAL Warp 和大图随机读取通常不应占满全部 CPU。
EVAL_IO_WORKERS = min(32, IO_WORKERS)

# 评估返回指标：mean / median / p90 / rmse / trimmed_mean。
EVAL_RETURN_METRIC = "trimmed_mean"

# 成功阈值：strict 用于严格判断，loose 用作宽松参考。
EVAL_SUCCESS_THRESH_STRICT = 5.0
EVAL_SUCCESS_THRESH_LOOSE = 10.0


# ==============================================================================
# 第三层：高级与内部配置（专项诊断或后端开发时修改）
# ==============================================================================

# --- 3.1 模型覆盖与权重路径 ---------------------------------------------------
# 消融实验或临时调参时填写；常规任务应保留为空。
MATCHER_PROFILE_OVERRIDES = {}

# None 表示使用 matcher profile 中的规范值。
MATCHER_CHECKPOINT_OVERRIDE = None
MATCHER_MODEL_CONFIG_OVERRIDE = None

VGG19_WEIGHT_PATH = r"weights/vgg19_bn-c79401a0.pth"
DINOV2_WEIGHT_PATH = r"weights/dinov2_vitl14_pretrain.pth"

# --- 3.2 Tile 加载、粗筛与空间 NMS 后端 --------------------------------------
# native loader 总线程预算与单 worker 上限。单 worker 为 0 时按
# “总预算 / DataLoader worker 数”自动计算，避免过度并发。
FAST_TILE_BATCH_MODE = "auto"  # auto / native / python
FAST_TILE_TOTAL_THREAD_BUDGET = min(32, os.cpu_count() or 8)
FAST_TILE_BATCH_THREADS_PER_WORKER = 0

SPATIAL_NMS_BACKEND = "auto"  # auto / native / python
SPATIAL_NMS_PARITY_DEBUG = False  # 诊断：双实现并行并断言结果一致。

# coverage 为非零像素比例，std 为标准化后 uint8 灰度标准差；
# 只剔除明显空白或无纹理 tile，不替代正式置信度策略。
FAST_TILE_MIN_COVERAGE = 0.05
FAST_TILE_MIN_STD = 2.0

# --- 3.3 匹配调度与后处理队列 -------------------------------------------------
MATCHER_GPU_QUEUE_DEPTH = 4
MATCHER_RAW_POST_QUEUE_DEPTH_PER_GPU = 4
MATCHER_POST_WORKERS = min(24, os.cpu_count() or 8)
MATCHER_POST_MAX_INFLIGHT_TILES = 0  # 0 表示 MATCHER_POST_WORKERS × 4。
MATCHER_DETERMINISTIC_LOCAL_RANSAC = False
MATCHER_COMPACT_HOST_BUFFERS_PER_GPU = 6
MATCHER_FEATURE_BATCH_CHUNK = 4

# --- 3.4 MatchAnything/ROMA 数值稳定性 ---------------------------------------
ROMA_GP_SOLVE_BACKEND = "AUTO"  # AUTO / CPU / GPU
ROMA_GP_SOLVE_JITTER = 1e-6
ROMA_GP_SOLVE_MAX_TRIES = 4
ROMA_GP_PINV_FALLBACK = True
ROMA_GP_STABILITY_VERBOSE = False

# --- 3.5 全局模型估计策略 -----------------------------------------------------
# 默认使用动态 Top-K；新策略可先通过 SHADOW_MODE 只记录指标。
GLOBAL_RANSAC_MODE = "dynamic_topk"
GLOBAL_RANSAC_SHADOW_MODE = ""  # usac_prosac_single / usac_magsac_single
GLOBAL_RANSAC_MIN_INLIERS = 4
GLOBAL_RANSAC_MIN_INLIER_RATIO = 0.01
GLOBAL_RANSAC_MIN_SPATIAL_COVERAGE = 0.01

# --- 3.6 评估实现细节 ---------------------------------------------------------
EVAL_MASK_MAX_DIM = 4096
EVAL_CORRELATION_MAX_SIZE = 512  # 0 表示不缩小。
EVAL_LDI_MAX_SIZE = 256
EVAL_MAX_PENDING_FACTOR = 2
EVAL_ATTEMPT_FACTOR = 32
EVAL_USE_DIRECT_READ = True
EVAL_RANDOM_SEED = 42
EVAL_FEATURE_METHOD = "GRAD_MAG"
EVAL_STRUCTURE_BLUR = 5
EVAL_LOW_TEXTURE_THRESH = 0.05
EVAL_PCR_THRESH = 0.05

# --- 3.7 Warp 边界、模型与输出安全校验 --------------------------------------
# 非 TRI 动态范围模型的 RANSAC/平移一致性阈值，单位：参考像素。
WARP_BOUNDS_RANSAC_THRESHOLD_PX = 5.0
# 同一参考像素 cell 内源坐标跨度超过此值时拒绝整组控制点。
WARP_SOURCE_CONFLICT_TOLERANCE_PX = 1.0

# POLY3 设计矩阵稳定性及稠密边界估计参数。
POLY3_MAX_DESIGN_CONDITION = 1e12
POLY3_BOUNDS_CONVERGENCE_PX = 0.5
POLY3_BOUNDS_MAX_LEVEL = 8
POLY3_BOUNDS_MARGIN_PX = 4.0

# TRI 全局 canonical lattice 的边界告警阈值；灾难级超界才 fail-closed。
TRI_BOUNDS_MARGIN_PX = 2.0

# True 时在相邻 *_registered 目录原子发布边缘条带及相对路径 VRT；
# RESULT_TIF_PATH 仍作为稳定兼容输出。
WARP_EXTENDED_BUNDLE = False

# 创建输出前的局部三角形安全阈值；异常三角形会使整个 Warp 失败。
TRI_LOCAL_MIN_ABS_AREA = 1e-6
TRI_LOCAL_AREA_RATIO_MIN = 1e-4
TRI_LOCAL_AREA_RATIO_MAX = 1e4
TRI_LOCAL_AFFINE_MAX_CONDITION = 1e6
TRI_NATIVE_BACKEND = "auto"  # auto / native / scipy
TRI_NATIVE_BIN_SIZE = 2048

# True 时物理网格采样要求有效 CRS；地理 CRS 使用影像中心局部 AEQD 米制平面。
WARP_PHYSICAL_SAMPLING_STRICT = True
# 0 表示不设置绝对输出像素配额；正整数表示部署环境的显式资源上限。
WARP_MAX_OUTPUT_PIXELS = 0
TRI_BASE_MODEL_MIN_INLIER_RATIO = 0.05
TRI_BASE_MODEL_MIN_COVERAGE = 1e-4
TRI_BASE_MODEL_MAX_CONDITION = 1e14
# WARP_MAX_INFLIGHT = 0

# --- 3.8 调试与可视化 ---------------------------------------------------------
ENABLE_TILE_VIS = False  # 保存 tile 级匹配连线图。
ENABLE_BATCH_DEBUG = False  # 检查 batch index 是否错位。
SAVE_INTERVAL = 10  # 开启 tile 可视化后，每处理此数量的 tile 保存一次。


# ==============================================================================
# 第四层：派生初始化（通常不要修改）
# ==============================================================================

# 导入配置模块时创建目录，确保后续阶段可直接写入。
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TILE_DEBUG_DIR, exist_ok=True)

# 外层已进行并行调度，因此限制底层线性代数库和 GDAL 内部线程，
# 避免多层线程池争抢 CPU。
gdal.SetConfigOption("GDAL_NUM_THREADS", "1")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
