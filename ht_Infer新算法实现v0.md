# ht\_Infer新算法实现v0

# 基于 `ht_infer` 新框架实现算法插件：从零到跑通的完整指南

> 本文基于真实跑通 `dw_seg_19c` 的经验写成，包含我在改造过程中踩过的坑、框架的隐性约定、完整可运行的配置示例和命令。
> 
> 

---

## 目录

1. 新框架是什么，旧框架是什么

2. 配置文件怎么写（含完整示例）

3. 目录结构约定（框架会自动创建这些路径）

4. 怎么实现一个算法插件（完整代码模板）

5. 怎么注册算法（必须的一步）

6. 怎么运行（单机一键 / 分阶段分布式）

7. 怎么看结果（文件 \+ metrics）

8. 我实现过程中遇到的所有问题（踩坑实录）

9. Checklist（写新算法前对照）

10. 附录：新旧对照表

---

## 一、新旧框架是什么

### 旧框架 \(`ht_apply` 时代\)

每个算法是一个**独立的 Python 脚本**，自己处理切图、推理、矢量化、回调、路径管理。典型的 `dw_seg_19c_helper.py` 有 587 行，所有逻辑耦合在一起：

```Plain Text
dw_seg_19c_helper.py
├── __init__()         硬编码路径、类别、权重
├── split_tif()        调 cztools.tif_tools.split_image_auto
├── inference()        调 cztools.mm_tools.seg_inference_mask
├── mask_2_shp()       调 cztools.tif_tools.mask_2_shapefile
├── fix_shp_class()    修正 class_name 字段
├── merge_small_polygon()  调 cztools.mask_tools.mergeSmallAreas
└── main()             参数解析、串行调用、回调、打包
```

**问题：**

- 10 个算法 = 10 份重复代码

- 路径/权重硬编码在脚本里

- 无法分布式（CPU/GPU 必须在同一台机器）

- 没有统一的 metrics

- 没有状态文件，无法断点续跑

### 新框架 \(`ht_infer` 时代\)

把流程拆成**三阶段**，每个阶段由统一的 Pipeline 调度，算法只负责自己那段的业务逻辑：

```Plain Text
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  preprocess │ ──► │    infer    │ ──► │ postprocess │
│  (CPU)      │     │   (GPU)     │     │  (CPU)      │
└─────────────┘     └─────────────┘     └─────────────┘
       │                   │                   │
       ▼                   ▼                   ▼
  tiles/            infer/masks/          post/result.shp
  split_info.json   metrics/infer.json    metrics/postprocess.json
  status/           status/               status/
  READY_FOR_INFER   READY_FOR_POSTPROCESS DONE
```

**算法插件**只需要实现三个方法：

```Python
class MyAlgorithm(Algorithm):
    def preprocess(self, context, metrics): ...
    def infer(self, context, metrics): ...
    def postprocess(self, context, metrics): ...
```

`context` 是 `JobContext`，统一管理所有输入输出路径。`metrics` 是 `StageMetrics`，框架自动帮你写 JSON 指标文件。

---

## 二、配置文件怎么写（含完整示例）

新框架用 JSON（或 YAML）配置驱动。旧版 `start.sh` 传命令行参数，新版 `dw19c-legacy` 子命令会自动把参数翻译成 JSON 配置文件，写入 `workspace/config/job.json`。

### 2\.1 配置文件结构

```JSON
{
  "job": {
    "id": "任务实例ID",
    "workspace": "/workspace/processed/<outputTag>/<taskInstanceId>"
  },
  "input": {
    "tif": "/workspace/TIF/<tifName>",
    "file_base_name": "dwfl"
  },
  "algorithm": {
    "name": "dw_seg_19c"
  },
  "tiling": {
    "size": 1024,
    "slide": 768,
    "filter_zero": true
  },
  "infer": {
    "cuda_id": "0"
  },
  "postprocess": {
    "remain_ids": null,
    "output_shp": "/workspace/DWFL/<outputTag>/shp_infer_<outputTag>.shp",
    "save_vis": false,
    "merge_small_polygon": {
      "enabled": false
    }
  }
}
```

### 2\.2 每个字段的详细说明

#### `job`（必填）

**注意：** `workspace` 不能是 `/` 或空串，否则 `schema.py` 会 `ValueError`。

#### `input`（必填）

**注意：** 旧版 `file_base_name` 硬编码为 `"dwfl"`，如果你换了一个 TIF 文件，这个前缀不需要改，只要保证唯一即可。

#### `algorithm`（必填）

可选字段：

- `config`：mmseg config `.py` 路径（不写则 fallback 到 `DW_SEG_19C_CFG` 环境变量，再 fallback 到 `cztools.utils.project_path()` 推导）

- `checkpoint`：模型权重 `.pth` 路径（不写则 fallback 到 `DW_SEG_19C_CKPT` 环境变量，再 fallback 到 `cztools.utils.nas_path()` 推导）

- `categories`：类别表 YAML/JSON 路径（不写则用算法插件里硬编码的 `CATEGORY_INFO`）

#### `tiling`

**注意：** `size` 和 `slide` 必须和模型训练时的输入分辨率一致，否则推理结果会错位。

#### `infer`

#### `postprocess`

### 2\.3 手动写配置文件的例子

如果你不想用 `dw19c-legacy` 自动生成，可以直接手写 JSON：

```JSON
{
  "job": {
    "id": "my_task_001",
    "workspace": "/shared/ht_jobs/my_task_001"
  },
  "input": {
    "tif": "/shared/data/my_image.tif",
    "file_base_name": "tile_prefix"
  },
  "algorithm": {
    "name": "dw_seg_19c",
    "config": "/workspace/weights/swin-base-upernet_cfg.py",
    "checkpoint": "/workspace/weights/swin-base-upernet.pth"
  },
  "tiling": {
    "size": 1024,
    "slide": 768,
    "filter_zero": true
  },
  "infer": {
    "cuda_id": "0",
    "batch_size": 1
  },
  "postprocess": {
    "remain_ids": [1, 3, 4],
    "output_shp": "/shared/results/my_result.shp",
    "save_vis": true,
    "max_vis": 5,
    "merge_small_polygon": {
      "enabled": true,
      "threshold": 50,
      "threads": 16
    }
  }
}
```

然后用三阶段分别运行：

```Bash
python -m ht_infer.cli preprocess  -c /shared/config/my_job.json
python -m ht_infer.cli infer       -c /shared/config/my_job.json
python -m ht_infer.cli postprocess -c /shared/config/my_job.json
```

---

## 三、目录结构约定

框架会按照 `job.workspace` 创建一套标准目录：

```Plain Text
workspace/
├── input/
│   └── source.tif              ← 可选，框架目前不自动拷贝，但预留
├── config/
│   └── job.json                ← 你的配置文件
├── tiles/
│   ├── dwfl_000001.tif
│   ├── dwfl_000002.tif
│   └── ...
├── metadata/
│   ├── split_info.json         ← 切片信息（原图坐标 ↔ 切片坐标 的映射）
│   └── manifest.json           ← tile 清单（tile_count + 每个 tile 的 id/path）
├── infer/
│   ├── masks/
│   │   ├── dwfl_000001.png     ← 推理输出（单通道 PNG，每个像素 = 类别 ID）
│   │   ├── dwfl_000002.png
│   │   └── ...
│   ├── probs/                  ← 可选：概率图
│   └── raw/                    ← 可选：检测 JSON/COCO 等
├── post/
│   ├── result.shp              ← 矢量化输出（默认路径）
│   ├── result.tif              ← 可选：合并后的大图 TIF
│   ├── vis/                    ← 可选：可视化 PNG
│   └── categories.json         ← 实际使用的类别表
├── metrics/
│   ├── preprocess.json         ← 切图指标
│   ├── infer.json              ← 推理指标
│   ├── postprocess.json        ← 后处理指标
│   └── metrics.jsonl           ← 全量指标日志（追加写入）
└── status/
    ├── READY_FOR_INFER         ← preprocess 完成后写入
    ├── READY_FOR_POSTPROCESS   ← infer 完成后写入
    ├── DONE                    ← postprocess 完成后写入
    └── FAILED                  ← 任意阶段失败时写入（含 error 信息）
```

**关键契约：**

1. `preprocess()` 结束前必须生成 `manifest.json`（通过 `build_tile_manifest()`）

2. `infer()` 生成的 PNG 数量必须与 `manifest.json` 的 `tile_count` 一致

3. `status/` 标记文件是分布式协调的机制——GPU 机器等 `READY_FOR_INFER`，CPU 机器等 `READY_FOR_POSTPROCESS`

---

## 四、怎么实现一个算法插件（完整代码模板）

假设你要实现一个新算法 `my_seg`，做某种语义分割。

在/workspace下clone代码

Git clone http://gitlab\.htwisdom\.local/luoshiyong/ht\_infer\.git



### 4\.1 目录结构

```Plain Text
adapter/ht_infer/
├── algorithms/
│   ├── base.py                ← 已有
│   ├── __init__.py
│   ├── landcover_dw19c/       ← 已有
│   │   ├── algorithm.py
│   │   ├── categories.py
│   │   └── __init__.py
│   └── my_seg/                ← 新建
│       ├── algorithm.py       ← 你的算法实现
│       ├── categories.py      ← 类别定义
│       └── __init__.py        ← 触发注册
```

### 4\.2 `categories.py` — 定义你的类别

```Python
from __future__ import annotations
from typing import Any, Dict, List

CATEGORY_INFO: List[Dict[str, Any]] = [
    {"id": 0, "name": "背景", "supercategory": "背景", "color": (0, 0, 0)},
    {"id": 1, "name": "目标A", "supercategory": "目标", "color": (255, 0, 0)},
    {"id": 2, "name": "目标B", "supercategory": "目标", "color": (0, 255, 0)},
]
```

**规则：**

- `id` 必须从 `0` 开始连续编号

- `name` 是中文名，会写入 SHP 的 `class_name` 字段

- `color` 是 `(R, G, B)` tuple，用于可视化

- 如果你不需要那么多类别，可以在 config 里用 `remain_ids` 过滤

### 4\.3 `algorithm.py` — 核心实现

```Python
from __future__ import annotations
import os
import time
from pathlib import Path
from typing import Any, Dict, List

from ht_infer.algorithms.base import Algorithm
from ht_infer.algorithms.my_seg.categories import CATEGORY_INFO
from ht_infer.config.loader import load_config
from ht_infer.core.context import JobContext
from ht_infer.core.metrics import StageMetrics, measure_stage
from ht_infer.core.registry import register_algorithm
from ht_infer.adapters import cztools_adapter
from ht_infer.io.manifest import build_tile_manifest, load_manifest


# 默认模型路径（可被 config 或环境变量覆盖）
_DEFAULT_CFG = os.environ.get("MY_SEG_CFG", "")
_DEFAULT_CKPT = os.environ.get("MY_SEG_CKPT", "")


class MySegAlgorithm(Algorithm):
    name = "my_seg"

    def _get_category_info(self, context: JobContext) -> List[Dict[str, Any]]:
        """根据 config 里的 remain_ids 过滤类别表。"""
        post_cfg = context.section("postprocess")
        remain_ids = post_cfg.get("remain_ids")
        if remain_ids is None:
            return CATEGORY_INFO
        remain_set = {int(x) for x in remain_ids}
        return [c for c in CATEGORY_INFO if int(c["id"]) in remain_set]

    def preprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        """切片：把大 TIF 切成 1024×1024 的小图。"""
        tiling = context.section("tiling")
        size = int(tiling.get("size", 1024))
        slide = int(tiling.get("slide", 768))
        filter_zero = bool(tiling.get("filter_zero", True))

        # 调用 cztools 切图
        cztools_adapter.split_image_auto(
            tif_path=context.source_tif,
            file_base_name=context.file_base_name,
            tiles_dir=context.artifacts.tiles_dir,
            size=size,
            slide=slide,
            filter_zero=filter_zero,
            split_info_path=context.artifacts.split_info,
        )

        # 生成 manifest（框架的契约：preprocess 必须产出 manifest）
        manifest = build_tile_manifest(context.artifacts.tiles_dir,
                                       context.artifacts.manifest)

        metrics.values.update({
            "source_tif": str(context.source_tif),
            "tiles_dir": str(context.artifacts.tiles_dir),
            "split_info": str(context.artifacts.split_info),
            "manifest": str(context.artifacts.manifest),
            "tile_count": manifest["tile_count"],
            "tile_size": size,
            "tile_slide": slide,
            "filter_zero": filter_zero,
        })

    def infer(self, context: JobContext, metrics: StageMetrics) -> None:
        """GPU 推理：对每个 tile 做语义分割，输出 PNG mask。"""
        algo_cfg = context.section("algorithm")
        infer_cfg = context.section("infer")

        # 路径优先级：config > 环境变量 > 硬编码默认值
        config_path = algo_cfg.get("config") or _DEFAULT_CFG
        checkpoint_path = algo_cfg.get("checkpoint") or _DEFAULT_CKPT

        if not config_path:
            raise ValueError("缺少 model config 路径：请在 config 中指定 algorithm.config，"
                             "或设置环境变量 MY_SEG_CFG")
        if not checkpoint_path:
            raise ValueError("缺少 checkpoint 路径：请在 config 中指定 algorithm.checkpoint，"
                             "或设置环境变量 MY_SEG_CKPT")

        cuda_id = infer_cfg.get("cuda_id", infer_cfg.get("device", "auto"))

        # 读 manifest 获取 tile 数量
        manifest = load_manifest(context.artifacts.manifest)
        tile_count = int(manifest.get("tile_count", 0))

        # 计时（只计 GPU 推理时间，不包含模型加载）
        started = time.time()
        cztools_adapter.seg_inference_mask(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            image_dir=context.artifacts.tiles_dir,
            result_dir=context.artifacts.masks_dir,
            cuda_id=cuda_id,
        )
        infer_seconds = time.time() - started

        # 统计实际输出的 mask 数量
        mask_count = len([p for p in context.artifacts.masks_dir.iterdir()
                          if p.is_file()])

        tile_fps = round(tile_count / infer_seconds, 6) if infer_seconds > 0 else None

        metrics.values.update({
            "config": str(config_path),
            "checkpoint": str(checkpoint_path),
            "cuda_id": str(cuda_id),
            "tile_count": tile_count,
            "mask_count": mask_count,
            "gpu_infer_seconds": round(infer_seconds, 6),
            "tile_fps": tile_fps,
        })

    def postprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        """CPU 后处理：mask 转 SHP + 修正 class_name + 可选合并小面。"""
        post_cfg = context.section("postprocess")
        category_info = self._get_category_info(context)
        output_shp = Path(post_cfg.get("output_shp") or context.artifacts.result_shp)

        # mask → SHP
        cztools_adapter.mask_2_shapefile(
            mask_dir=context.artifacts.masks_dir,
            split_info_path=context.artifacts.split_info,
            output_shp=output_shp,
            category_info=category_info,
        )

        # 修正 class_name 字段
        feature_count = cztools_adapter.fix_shp_class_names(output_shp, category_info)

        # 可选：保存可视化
        vis_count = 0
        if bool(post_cfg.get("save_vis", False)):
            vis_count = cztools_adapter.save_mask_visualizations(
                tiles_dir=context.artifacts.tiles_dir,
                masks_dir=context.artifacts.masks_dir,
                output_dir=context.artifacts.vis_dir,
                category_info=CATEGORY_INFO,  # 用全类别表做可视化
                max_show=int(post_cfg.get("max_vis", 10)),
            )

        # 可选：合并小面
        merged_output = None
        merge_cfg = post_cfg.get("merge_small_polygon") or {}
        if merge_cfg.get("enabled"):
            threshold = int(merge_cfg.get("threshold", 50))
            merged_output = output_shp.with_name(
                f"{output_shp.stem}_msp{output_shp.suffix}")
            cztools_adapter.merge_small_areas(
                output_shp, merged_output,
                threshold=threshold,
                thread_num=int(merge_cfg.get("threads", 16)),
            )

        # 保存类别表（方便下游读取）
        category_path = context.artifacts.post_dir / "categories.json"
        category_path.write_text(
            __import__("json").dumps(category_info, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        metrics.values.update({
            "masks_dir": str(context.artifacts.masks_dir),
            "split_info": str(context.artifacts.split_info),
            "output_shp": str(output_shp),
            "feature_count": feature_count,
            "category_count": len(category_info),
            "categories": str(category_path),
            "vis_count": vis_count,
            "merged_output": str(merged_output) if merged_output else None,
        })


# 注册算法（必须在模块顶层执行）
register_algorithm("my_seg", MySegAlgorithm)
```

### 4\.4 `init.py` — 触发注册

在init文件导入写好的算法（/workspace/ht\_infer/algorithms/**init**\.py）

```Python
from ht_infer.algorithms.my_seg.algorithm import MySegAlgorithm  # noqa: F401
```

**为什么需要这行？** `registry.py` 里的 `get_algorithm()` 有个懒加载逻辑：如果注册表为空，会 import `landcover_dw19c.algorithm`。如果你的新算法没有被任何地方 import，注册表里就没有它。在 `init.py` 里 import 你的算法模块，确保它被加载、注册。

---

## 五、怎么注册算法

有两种方式：

### 方式 A：在算法模块里 self\-register（推荐）

就是上面的 `register_algorithm("my_seg", MySegAlgorithm)`。只要你的算法模块被 import 过一次，就会自动注册。

### 方式 B：在 `init.py` 里统一注册

如果你有多个算法，可以在 `algorithms/init.py` 里集中 import：

```Python
from ht_infer.algorithms.landcover_dw19c.algorithm import DwSeg19cAlgorithm  # noqa
from ht_infer.algorithms.my_seg.algorithm import MySegAlgorithm  # noqa
from ht_infer.algorithms.water_seg.algorithm import WaterSegAlgorithm  # noqa
```

### 注册名必须唯一

```Python
register_algorithm("dw_seg_19c", DwSeg19cAlgorithm)   # 已注册
register_algorithm("my_seg", MySegAlgorithm)           # OK
register_algorithm("my_seg", AnotherAlgorithm)         # ValueError: Algorithm already registered
```

---

## 六、怎么运行

### 

### 6\.2 方式二：原生三阶段命令（分布式部署用）

如果你要 CPU 和 GPU 分开跑：

```Bash
# ── CPU 机器 ──
python -m ht_infer.cli preprocess -c /shared/job.json
# 等待 tiles/ 和 status/READY_FOR_INFER 生成后，把共享盘挂载到 GPU 机器

# ── GPU 机器 ──
python -m ht_infer.cli infer -c /shared/job.json
# 等待 infer/masks/ 和 status/READY_FOR_POSTPROCESS 生成后，把共享盘挂载回 CPU 机器

# ── CPU 机器 ──
python -m ht_infer.cli postprocess -c /shared/job.json
```

**注意：** `infer` 和 `postprocess` 默认 `require_markers=True`，会检查前一个阶段的标记文件是否存在。如果标记不存在会报 `RuntimeError: Required status marker is missing`。

如果只想跳过标记检查（比如本地调试）：

```Bash
python -m ht_infer.cli infer -c /shared/job.json --no-require-marker
```

### 6\.3 方式三：`run-local`（单机一键，调试用）

```Bash
python -m ht_infer.cli run-local -c /shared/job.json
```

内部顺序执行三个 stage，`require_markers` 全设为 `False`。

### 6\.4 Docker 运行（完整命令）

```Bash
docker run -it --gpus='"device=2"' --net=host \
  -v /mnt/gis_storage/scan-disk/01】项目/22】华兴/tif_20260515_nirier1_50_L5_20260518:/workspace/TIF \
  -v /data/workdir/2026/DWFL:/workspace/DWFL \
  -v /data/workdir/xksz_test/api_config.py:/workspace/api_config.py \
  -v /data/workdir/xksz_test/adapter:/workspace/adapter \
  dwfl:v2.0.2 \
  /bin/bash /workspace/start.sh \
    --tifName tif_20260515_nirier1_50_L5_20260518.tif \
    --outputTag nirier1 \
    --callbackMode XKSZ_HT_WJ \
    --taskInstanceId 899420965652398144 \
    --cudaId 0
```

**新增的 volume mount：** `-v /data/workdir/xksz_test/adapter:/workspace/adapter`，把改好的 `ht_infer` \+ `cztools` \+ `cztools_infer` 挂进容器。原来的镜像里 `/workspace` 下只有旧的 `ht_apply` 和 `cztools`，现在用新框架必须把 `adapter/` 目录也挂进去。

---

## 七、怎么看结果

### 7\.1 最终产物

```Plain Text
/workspace/DWFL/
└── nirier1/
    └── shp_infer_nirier1.shp    ← 最终矢量结果
        shp_infer_nirier1.dbf    ← 属性表（含 class_id, class_name）
        shp_infer_nirier1.shx
        shp_infer_nirier1.prj
        shp_infer_nirier1.cpg
```

打包后：

```Plain Text
/workspace/DWFL/nirier1.zip    ← 最终交付物
```

**注意：** 打包成功后原始目录会被 `rmtree` 删除，只留 `.zip`。

### 7\.2 中间产物

```Plain Text
/workspace/processed/
└── nirier1/
    └── 899420965652398144/
        ├── config/
        │   └── job.json                    ← 本次任务的完整配置
        ├── tiles/
        │   ├── dwfl_000001.tif
        │   ├── dwfl_000002.tif
        │   └── ...                         ← 切片数量 = tile_count
        ├── metadata/
        │   ├── split_info.json             ← 切片坐标映射（用于 mask→shp 时还原到原图坐标）
        │   └── manifest.json               ← tile 清单
        ├── infer/
        │   └── masks/
        │       ├── dwfl_000001.png         ← 推理 mask
        │       ├── dwfl_000002.png
        │       └── ...
        ├── post/
        │   ├── result.shp                  ← 矢量化中间结果
        │   └── categories.json             ← 实际使用的类别表
        ├── metrics/
        │   ├── preprocess.json
        │   ├── infer.json
        │   ├── postprocess.json
        │   └── metrics.jsonl
        └── status/
            ├── READY_FOR_INFER
            ├── READY_FOR_POSTPROCESS
            └── DONE
```

### 7\.3 Metrics 解读

#### `metrics/preprocess.json`

```JSON
{
  "stage": "preprocess",
  "job_id": "899420965652398144",
  "algorithm": "dw_seg_19c",
  "started_at": 1719991234.56,
  "finished_at": 1719991245.78,
  "wall_seconds": 11.22,
  "source_tif": "/workspace/TIF/tif_20260515_nirier1_50_L5_20260518.tif",
  "tiles_dir": "/workspace/processed/nirier1/899420965652398144/tiles",
  "split_info": "/workspace/processed/nirier1/899420965652398144/metadata/split_info.json",
  "manifest": "/workspace/processed/nirier1/899420965652398144/metadata/manifest.json",
  "tile_count": 256,
  "tile_size": 1024,
  "tile_slide": 768,
  "filter_zero": true
}
```

**关键字段：** `tile_count` = 实际切出的 tile 数量（过滤全零后的）。

#### `metrics/infer.json`

```JSON
{
  "stage": "infer",
  "job_id": "899420965652398144",
  "algorithm": "dw_seg_19c",
  "started_at": 1719991245.78,
  "finished_at": 1719991320.12,
  "wall_seconds": 74.34,
  "config": "/workspace/ht_apply/.../swin-base-upernet_4xb2-12k_0430dataset-16c-1024_finetune_cfg.py",
  "checkpoint": "/home/nas/pth/dw/swin-base-upernet_4xb2-12k_0430dataset-16c-1024_finetune_i12000_260511.pth",
  "cuda_id": "0",
  "tile_count": 256,
  "mask_count": 256,
  "gpu_infer_seconds": 68.5,
  "tile_fps": 3.738
}
```

**关键字段：**

- `gpu_infer_seconds`：纯 GPU 推理时间（`time.time()` 前后差，不包含模型加载）

- `tile_fps`：`tile_count / gpu_infer_seconds`，衡量 GPU 吞吐

- `mask_count` 应该等于 `tile_count`，如果不一致说明有 tile 推理失败

#### `metrics/postprocess.json`

```JSON
{
  "stage": "postprocess",
  "job_id": "899420965652398144",
  "algorithm": "dw_seg_19c",
  "started_at": 1719991320.12,
  "finished_at": 1719991335.45,
  "wall_seconds": 15.33,
  "masks_dir": "/workspace/processed/nirier1/899420965652398144/infer/masks",
  "split_info": "/workspace/processed/nirier1/899420965652398144/metadata/split_info.json",
  "output_shp": "/workspace/DWFL/nirier1/shp_infer_nirier1.shp",
  "feature_count": 1847,
  "category_count": 4,
  "categories": "/workspace/processed/nirier1/899420965652398144/post/categories.json",
  "vis_count": 0,
  "merged_output": null
}
```

**关键字段：**

- `feature_count`：最终 SHP 里的要素数量

- `category_count`：实际保留的类别数量（`remain_ids` 过滤后）

- `merged_output`：如果启用了小面合并，这里是合并后的 SHP 路径

#### `metrics/metrics.jsonl`

全量指标日志，每行一个 JSON：

```JSON
{"stage": "preprocess", "job_id": "899420965652398144", "algorithm": "dw_seg_19c", "started_at": 1719991234.56, "finished_at": 1719991245.78, "wall_seconds": 11.22, ...}
{"stage": "infer", "job_id": "899420965652398144", "algorithm": "dw_seg_19c", "started_at": 1719991245.78, "finished_at": 1719991320.12, "wall_seconds": 74.34, ...}
{"stage": "postprocess", "job_id": "899420965652398144", "algorithm": "dw_seg_19c", "started_at": 1719991320.12, "finished_at": 1719991335.45, "wall_seconds": 15.33, ...}
```

适合用 `jq` 或日志系统聚合。

### 7\.4 快速验证命令

```Bash
# 1. 检查 tile 数量
ls /workspace/processed/nirier1/899420965652398144/tiles/ | wc -l

# 2. 检查 mask 数量（应该等于 tile_count）
ls /workspace/processed/nirier1/899420965652398144/infer/masks/ | wc -l

# 3. 检查 SHP 要素数
python3 -c "
import geopandas as gpd
gdf = gpd.read_file('/workspace/DWFL/nirier1/shp_infer_nirier1.shp')
print(f'要素数: {len(gdf)}')
print(f'类别分布:\n{gdf[\"class_id\"].value_counts().sort_index()}')
"

# 4. 检查推理耗时
python3 -c "
import json
with open('/workspace/processed/nirier1/899420965652398144/metrics/infer.json') as f:
    d = json.load(f)
print(f'tile_count: {d[\"tile_count\"]}')
print(f'mask_count: {d[\"mask_count\"]}')
print(f'gpu_infer_seconds: {d[\"gpu_infer_seconds\"]}')
print(f'tile_fps: {d[\"tile_fps\"]}')
"

# 5. 检查 status 标记
ls /workspace/processed/nirier1/899420965652398144/status/
# 应该看到 READY_FOR_INFER, READY_FOR_POSTPROCESS, DONE
```

---

## 八、踩坑实录

### 坑 1：`PYTHONPATH` 顺序错误导致 `io` 模块被遮蔽（致命）

**现象：**

```Plain Text
Fatal Python error: init_sys_streams: can't initialize sys standard streams
AttributeError: module 'io' has no attribute 'open'
```

**根因：**`ht_infer` 包内有一个子目录 `io/`（用于 shared\-fs 状态文件操作）。当 `ht_infer` 的**目录**被直接加入 `PYTHONPATH` 时：

```Bash
# 错误方式
export PYTHONPATH=/workspace/adapter/ht_infer:$PYTHONPATH
```

Python 的 import 机制会查找 `ht_infer/io/` 来满足 `import io`，因为包内子目录优先级高于内置模块。但 `ht_infer/io/init.py` 只是一个 docstring，没有 `open` 函数。Python 在初始化标准流（stdin/stdout/stderr）时需要 `io.open`，找不到就直接崩了。

**修复：**

```Bash
# 正确方式：把 ht_infer 的父目录加进 PATH
export PYTHONPATH=/workspace/adapter:/workspace:$PYTHONPATH
```

这样 `import ht_infer` 能找到包（因为 `/workspace/adapter` 下有 `ht_infer/` 目录），而 `import io` 仍然能命中 Python 内置的 `io` 模块。

**我的解决方式：** 在 `start.sh` 里加了详细注释，解释为什么要用父目录而非包目录。

---

### 坑 2：`cztools` 重构后 `mm_tools` 模块被移除

**现象：**

```Plain Text
ImportError: cannot import name 'seg_inference_mask' from 'cztools.mm_tools'
```

**根因：**`cztools` 重构为**纯 CPU/GIS 工具库**，所有 AI 推理能力被抽到了独立的 `cztools_infer` 包。旧版代码中无处不在的 `from cztools import mm_tools` 在新结构下完全不可用。

**修复：**
在 `adapters/cztools_adapter.py` 里实现**双路径 fallback**：

```Python
def seg_inference_mask(config_path, checkpoint_path, image_dir, result_dir, cuda_id="auto"):
    Path(result_dir).mkdir(parents=True, exist_ok=True)

    # 优先走新推理库
    try:
        from cztools_infer.backends.mm.segmentor import mmseg_inference_mask
        mmseg_inference_mask(
            str(config_path), str(checkpoint_path),
            str(image_dir), str(result_dir),
            cuda_id=int(cuda_id) if str(cuda_id).isdigit() else 0,
        )
        return
    except ImportError:
        pass

    # 兜底：旧环境仍然有 cztools.mm_tools
    from cztools import mm_tools as mmt
    mmt.seg_inference_mask(...)
```

**注意：** `cuda_id` 参数在旧版 `cztools.mm_tools` 里直接传字符串（`device=f'cuda:{cuda_id}'`），而新版 `cztools_infer` 需要 `int`。所以做了类型转换：`int(cuda_id) if str(cuda_id).isdigit() else 0`。

**教训：** 新框架的 `adapters/` 是唯一允许同时 import `cztools` 和 `cztools_infer` 的地方。框架核心代码和算法插件**不应该**直接 `import cztools`。

---

### 坑 3：`cztools` 顶层 `init.py` 的 eager import 链

**现象：**

```Plain Text
ImportError: cannot import name 'HfHubHTTPError' from 'huggingface_hub'
```

**根因：**
重构后的 `cztools/init.py` 在包初始化时 **eager import** 了所有子模块：

```Python
from . import (
    application, cloud_mask, coco, coco_tools, dataset, dota_tools,
    edge_detection, env_tools, flow, image_compress, image_tools,
    mask_tools, metainfo, polygan_tools, registration_detection,
    shadow_mask, shape_regularization, tif_tools, utils,
)
```

其中 `dataset/huggingface_download.py` import 了 `huggingface_hub.HfHubHTTPError`，但容器里的 `huggingface_hub` 版本太旧，没有这个符号。只要你写了 `import cztools` 或 `from cztools import *`，就会触发整个 import 链，报错。

**修复：**
永远只 import 你需要的子模块：

```Python
# 正确
from cztools import tif_tools as tt
from cztools import mask_tools as mt
from cztools import utils

# 错误（会触发 eager import 全链）
import cztools
from cztools import *
```

当前 `ht_infer` 的 adapter 已经是按子模块 import，没有触发这个问题。但如果你在新算法里不小心写了 `import cztools`，就会踩坑。

**额外建议：** 如果 `cztools` 的顶层 `init.py` 是你团队维护的，建议改成 lazy import，或者至少把 `dataset` 从顶层 import 里移除（因为 `dataset` 与推理无关）。

---

### 坑 4：模型默认路径依赖 `cztools.utils.project_path()`

**现象：**
模型加载时报 `FileNotFoundError`，因为推导出的路径不存在。

**根因：**`DwSeg19cAlgorithm._default_config_path()` 和 `_default_checkpoint_path()` 的 fallback 逻辑：

```Python
def _default_config_path():
    override = os.environ.get("DW_SEG_19C_CFG")
    if override:
        return override
    try:
        from cztools import utils
        return f"{utils.project_path()}/{LEGACY_CONFIG_REL}"
    except Exception:
        return f"/workspace/{LEGACY_CONFIG_REL}"
```

`cztools.utils.project_path()` 返回的是 `cztools` 包的安装根目录。如果 `cztools` 是从 `/workspace/adapter/cztools` 加入 `PYTHONPATH` 的，那么 `project_path()` 返回 `/workspace/adapter/cztools`，推导出的路径是 `/workspace/adapter/cztools/ht_apply/...`，这显然不存在。

**修复：**

- 第一个 fallback 是环境变量 `DW_SEG_19C_CFG` / `DW_SEG_19C_CKPT`，**最可靠**

- 第二个 fallback 是硬编码 `/workspace/...`，因为容器里 `ht_apply` 在 `/workspace` 下

- `cztools.utils` 的 fallback 只在外层都失败时才用，且当前容器里 `/workspace/ht_apply/...` 确实存在，所以没问题

**写新算法时的建议：**

```Python
# 推荐：config > 环境变量 > 硬编码默认值
_config = algo_cfg.get("config") or os.environ.get("MY_SEG_CFG") or "/default/path/cfg.py"
```

不要依赖 `cztools.utils.project_path()` 推导业务路径，因为包的位置会变。

---

### 坑 5：`legacy_dw19c` 自动生成的 `job.json` 里 `workspace` 路径包含 `taskInstanceId`

**现象：**
当你用 `--outputTag nirier1 --taskInstanceId 899420965652398144` 运行时，workspace 是：

```Plain Text
/workspace/processed/nirier1/899420965652398144
```

如果你后续想手动跑三阶段，需要确保这个目录存在（`pipeline.py` 的 `JobContext.from_config()` 会调 `ArtifactPaths.ensure_base_dirs()`，自动创建，所以没问题）。但如果你的脚本在其他地方硬编码了 `/workspace/processed/nirier1/` 而没有包含 `taskInstanceId` 子目录，就会找不到文件。

**修复：**

- 用 `run-local` 或 `dw19c-legacy` 时，不需要关心这个，框架自动处理

- 手动写 `job.json` 时，`job.workspace` 建议包含 `taskInstanceId`，防止并发任务互相干扰

---

### 坑 6：`classId` 参数在旧版和新版的过滤时机不同

**旧版行为：**`mask_2_shp(keep_class_ids=...)` 先生成全类别 SHP，然后在 `fix_shp_class()` 里用 `gdf = gdf[gdf["class_id"].isin(keep_class_ids)]` **过滤 SHP**。

**新版行为：**`_category_info()` 在 `postprocess()` 开始时就用 `remain_ids` 过滤 `CATEGORY_INFO`，过滤后的 `category_info` 传给 `mask_2_shapefile()`，**只有保留的类别会被写入 SHP**。

**影响：**

- 最终 SHP 内容一致（都是 `remain_ids` 里的类别）

- 但中间产物不同：旧版有全类别 SHP，新版只有子集

- 如果下游脚本依赖全类别中间文件，需要调整

---

### 坑 7：回调 URL 为空时旧代码的行为

**旧版：**`globals()[args.callbackMode]` 取到空串后，`post_progress` 会尝试 POST 到空 URL，报 `requests.InvalidURL`。

**新版：**`_resolve_callback_url()` 会返回空串，`post_progress()` 检测到空串直接 skip：

```Python
if not progress_api:
    print(f"[progress] skip empty callback url payload={payload}")
    return
```

所以 `XKSZ_HT_WJ = ""` 不再报错。

---

### 坑 8：`status` 标记文件对本地调试的影响

```Bash
# 如果你已经手动跑过 preprocess，想单独跑 infer
python -m ht_infer.cli infer -c job.json
# 如果 status/READY_FOR_INFER 存在，OK
# 如果不存在，报 RuntimeError
```

**解决：** 本地调试用 `run-local`，它内部 `require_markers=False`：

```Bash
python -m ht_infer.cli run-local -c job.json
```

分布式部署时，确保每个阶段完成后再跑下一个，标记文件会自动创建。

---

### 坑 9：`batch_size` 在新旧框架中的默认值不同

旧版 `cztools.mm_tools.seg_inference_mask` 默认 batch\_size=1（单图推理）。新版 `cztools_infer.backends.mm.segmentor.MmsegInferencer` 默认也是 `batch_size=1`。

但如果你在 config 里写了 `"batch_size": 8`，新版会按 8 张图一批推理。mmseg 的 `inference_model` 支持 list 输入，但要注意 GPU 显存是否够。

**建议：** 默认不写 `batch_size`，让后端自己决定。如果显存够，可以尝试 2\-4。

---

### 坑 10：`PYTHONPATH` 里 `/workspace` 的顺序

```Bash
export PYTHONPATH=/workspace/adapter:/workspace:${PYTHONPATH}
```

`/workspace` 在 `/workspace/adapter` 之后。这意味着 `import ht_infer` 会从 `/workspace/adapter/ht_infer` 找到包，而不是 `/workspace/ht_infer`（如果存在的话）。

当前容器里 `/workspace` 下没有 `ht_infer` 包，所以没问题。但如果以后你在 `/workspace` 里也放了一个 `ht_infer`，import 会冲突。建议保持 `adapter/` 在 PATH 前面。

---

## 九、Checklist

### 实现新算法前

* [ ] 确认 `cztools` 的子模块能满足你的 CPU 需求（`tif_tools`、`mask_tools`、`gpd_tools`、`utils`）

* [ ] 确认 `cztools_infer` 有对应的推理后端（`mm`、`onnx`、`trt`、`torch`），如果没有需要自己实现 `Inferencer` 协议

* [ ] 在 `algorithms/<name>/categories.py` 里定义 `CATEGORY_INFO`

* [ ] 在 `algorithms/<name>/init.py` 里 import 算法模块

* [ ] 在 `algorithms/<name>/algorithm.py` 里实现 `preprocess / infer / postprocess` 三个方法

* [ ] 调用 `register_algorithm("<name>", YourClass)` 注册

### 实现过程中

* [ ] `preprocess()` 结束前调用 `build_tile_manifest()`，写 `tile_count` 到 metrics

* [ ] `infer()` 结束后统计 `mask_count`，确认等于 `tile_count`

* [ ] `infer()` 里用 `time.time()` 计时，写 `gpu_infer_seconds` 和 `tile_fps` 到 metrics

* [ ] `postprocess()` 不要硬编码输出路径，优先读 `context.section("postprocess").get("output_shp")`

* [ ] 所有耗时节块用 `with measure_stage(stage, ...) as metrics:` 包裹

* [ ] 出错时抛出异常，让 `pipeline.py` 自动写 `status/FAILED`

* [ ] Adapter 函数优先 try `cztools_infer`，兜底 `cztools`

* [ ] 不要在框架核心代码里 `import cztools`（顶层），只 import 子模块

### 运行前

* [ ] `PYTHONPATH=/workspace/adapter:/workspace:$PYTHONPATH`

* [ ] `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`

* [ ] `/workspace/api_config.py` 已挂载（如果需要回调）

* [ ] 模型 cfg 和 ckpt 路径可通过 config 或环境变量 `DW_SEG_19C_CFG` / `DW_SEG_19C_CKPT` 访问

* [ ] Docker 里挂载了 `adapter/` 目录

### 运行后

* [ ] `status/DONE` 文件存在

* [ ] `mask_count == tile_count`

* [ ] `feature_count > 0`（SHP 有要素）

* [ ] `metrics/infer.json` 里 `tile_fps` 是合理数值

* [ ] 最终 `.zip` 文件大小正常（不是 0 字节）

---

## 十、附录：新旧对照表

### 入口对照

### API 对照

### 路径对照

### Metrics 对照



