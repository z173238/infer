# Multi-Model Registration 的 ht_infer 接入与使用

本目录提供 `multi_model_registration` 算法插件，用于把 `ht` 分支的
`main.py` 作为黑盒配准后端接入 `ht_infer`。本次接入已经把运行源码放入
`backend_project/`，因此 `algorithm.project_root` 可省略；如服务器另有独立
checkout，也可显式配置该字段或环境变量 `MULTI_MODEL_REGISTRATION_ROOT` 覆盖。

插件不重复实现切片、匹配、筛点、Warp、评估或矢量变换。三个阶段的职责是：

```text
preprocess  校验双影像、可选 SHP、工程目录和入口，生成单任务 manifest
infer       在独立子进程中执行 multi-model-registration/main.py
postprocess 校验配准产物，并发布到 ht_infer 的标准 post 目录
```

## 1. 前置条件

当前插件已经把配准后端收在算法目录中，部署时需要保持以下目录完整：

```text
/workspace/adapter/ht_infer/algorithms/multi_model_registration/
├── algorithm.py
├── backend_project/
│   ├── main.py
│   ├── config.py
│   ├── configs/
│   └── multi_model_registration/
└── multi_model_registration.json
```

还需要满足以下条件：

- `ht_infer` 可以正常执行 `python -m ht_infer.cli --help`。
- 配准工程所使用的 Python 环境可以执行 `main.py --help`。
- A/B 影像、可选 Shapefile、模型权重均能在运行机器或容器内访问。
- 完整配准需要可用的 GDAL、PyTorch 和模型依赖；GPU 运行时需要正确挂载 CUDA。
- `job.workspace` 必须是可写目录，不能是 `/` 或空字符串。

`ht_infer` 和配准后端可以使用不同的 Python 环境。插件运行在 `ht_infer`
环境中，实际配准子进程由 `algorithm.python_executable` 指定。

## 2. 安装插件

部署时把整个 `multi_model_registration/`（包含 `backend_project/`）复制到目标
`ht_infer/algorithms/`，不要只复制 `algorithm.py`。

然后在目标文件：

```text
/workspace/adapter/ht_infer/algorithms/__init__.py
```

保留原有导入，并增加：

```python
from ht_infer.algorithms.multi_model_registration.algorithm import (  # noqa: F401
    MultiModelRegistrationAlgorithm,
)
```

该导入会执行模块末尾的：

```python
register_algorithm("multi_model_registration", MultiModelRegistrationAlgorithm)
```

因此配置中的算法名必须严格写成：

```json
{"algorithm": {"name": "multi_model_registration"}}
```

### 验证插件导入

`PYTHONPATH` 必须加入 `ht_infer` 包的父目录，而不是包目录本身：

```bash
export PYTHONPATH=/workspace/adapter:${PYTHONPATH:-}

python -c "from ht_infer.algorithms.multi_model_registration.algorithm import MultiModelRegistrationAlgorithm; print(MultiModelRegistrationAlgorithm.name)"
```

预期输出：

```text
multi_model_registration
```

不要把 `/workspace/adapter/ht_infer` 直接加入 `PYTHONPATH`。`ht_infer` 内部的
`io/` 目录可能遮蔽 Python 标准库 `io`，导致解释器启动或标准流初始化失败。

## 3. 准备配准后端环境

先使用准备执行配准任务的解释器检查当前工程：

```bash
export MMR_PYTHON=/path/to/multi-model-registration-env/bin/python

cd /workspace/adapter/ht_infer/algorithms/multi_model_registration/backend_project
"$MMR_PYTHON" main.py --help
```

如果 `ht_infer` 与配准工程共用同一个环境，可以在配置中省略
`algorithm.python_executable`，插件会使用当前 `sys.executable`。生产环境建议
显式填写绝对路径，以避免 ht_infer 服务进程与交互式终端使用了不同环境。

权重可继续放在当前工程的 `weights/` 约定目录中，也可以通过
`infer.model_weight` 指定本次任务的权重文件。未设置时，由当前
`config.py` 和所选 matcher profile 决定默认权重位置。

## 4. 配置任务

可以从本目录的 `multi_model_registration.json` 开始：

```bash
cp \
  /workspace/adapter/ht_infer/algorithms/multi_model_registration/multi_model_registration.json \
  /shared/config/registration_001.json
```

完整配置示例：

```json
{
  "job": {
    "id": "registration_001",
    "workspace": "/shared/ht_jobs/registration_001"
  },
  "input": {
    "tif": "/shared/data/reference.tif",
    "file_base_name": "registration",
    "img_a": "/shared/data/reference.tif",
    "img_b": "/shared/data/moving.tif",
    "img_a_type": "AUTO",
    "img_b_type": "AUTO",
    "shp": null
  },
  "algorithm": {
    "name": "multi_model_registration",
    "entrypoint": "main.py",
    "python_executable": "/path/to/multi-model-registration-env/bin/python"
  },
  "tiling": {},
  "infer": {
    "cuda_id": "0",
    "matcher_profile": "matchanything_roma",
    "model_weight": null,
    "tile_size": 672,
    "batch_size": 32,
    "enable_coarse": false,
    "only_generate_matches": false
  },
  "postprocess": {
    "save_only_one": false,
    "publish_result_tif": true,
    "publish_matches": true,
    "publish_visualization": true
  }
}
```

### 配置字段

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `job.id` | 是 | ht_infer 任务标识。 |
| `job.workspace` | 是 | 本次任务的独立可写工作目录。 |
| `input.tif` | 兼容字段 | 指向 A 影像，用于兼容仍强制要求单个 TIF 的旧 schema；插件本身不读取该字段。 |
| `input.file_base_name` | 兼容字段 | 当前平台 schema 必填，可固定写 `registration`；插件本身不读取。 |
| `input.img_a` | 是 | 参考影像 A。必须是存在的文件。 |
| `input.img_b` | 是 | 待配准影像 B。必须是存在的文件。 |
| `input.img_a_type` | 否 | `AUTO`、`RGB`、`SAR` 或 `GRAY`，默认 `AUTO`。 |
| `input.img_b_type` | 否 | `AUTO`、`RGB`、`SAR` 或 `GRAY`，默认 `AUTO`。 |
| `input.shp` | 否 | 需要随 B 影像联动配准的 `.shp` 文件；不需要时写 `null`。 |
| `algorithm.name` | 是 | 固定为 `multi_model_registration`。 |
| `algorithm.project_root` | 否 | 省略时使用随插件提供的 `backend_project/`；也可指向服务器上的独立 checkout。 |
| `algorithm.entrypoint` | 否 | 相对于 `project_root` 的入口，默认 `main.py`；禁止指向工程目录外部。 |
| `algorithm.python_executable` | 否 | 执行配准后端的 Python 解释器，默认使用 ht_infer 当前解释器。 |
| `infer.cuda_id` | 否 | 写入子进程 `CUDA_VISIBLE_DEVICES`；`auto` 表示继承父进程环境。 |
| `infer.matcher_profile` | 否 | 例如 `matchanything_roma`、`loftr_ir`、`xoftr`、`sfoc_fastncc`。省略时继承根配置。 |
| `infer.model_weight` | 否 | 本次任务的 checkpoint 覆盖路径。 |
| `infer.tile_size` | 否 | 传给 `main.py --tile-size`，必须满足对应 profile 的输入倍数要求。 |
| `infer.batch_size` | 否 | 每张可见 GPU 的 batch size。 |
| `infer.enable_coarse` | 否 | 为 `true` 时传入 `--enable-coarse`。 |
| `infer.only_generate_matches` | 否 | 为 `true` 时只生成匹配点，不要求栅格和矢量结果。 |
| `postprocess.save_only_one` | 否 | 为 `true` 时在 infer 阶段传入 `--save-only-one`。 |
| `postprocess.publish_result_tif` | 否 | 是否复制最终栅格到标准 `post/registered.tif`，默认 `true`。 |
| `postprocess.publish_matches` | 否 | 是否复制 `matches_global.npz` 到 `post/`，默认 `true`。 |
| `postprocess.publish_visualization` | 否 | 是否发布最新匹配可视化，默认 `true`。 |

布尔字段只有为 `true` 时才会转换成 `main.py` 的 `store_true` 参数。不要把
`"false"` 写成字符串，因为非空字符串在 Python 中会被判断为真。

### ht_infer schema 兼容

旧版 `ht_infer` schema 可能只认识 `input.tif`，并拒绝 `img_a`、`img_b`、
`project_root` 等扩展字段。如果加载配置时报“extra fields”或未知字段错误，需要在
目标 `ht_infer` 的 schema 中允许上述算法专属字段。

不要把 A/B 影像合并成一个字段，也不要让 ht_infer 再次切片。当前配准后端会自行
读取 GeoTIFF、计算重叠范围并完成多尺度切片；外部重复切片会改变坐标语义。

## 5. 运行任务

先设置正确的模块搜索路径：

```bash
export PYTHONPATH=/workspace/adapter:${PYTHONPATH:-}
export JOB_CONFIG=/shared/config/registration_001.json
```

### 三阶段运行

```bash
python -m ht_infer.cli preprocess  -c "$JOB_CONFIG"
python -m ht_infer.cli infer       -c "$JOB_CONFIG"
python -m ht_infer.cli postprocess -c "$JOB_CONFIG"
```

各阶段成功后，ht_infer 会通过 `status/` 标记协调下一阶段。正常顺序为：

```text
preprocess
  -> status/READY_FOR_INFER
infer
  -> status/READY_FOR_POSTPROCESS
postprocess
  -> status/DONE
```

任何阶段抛出异常时应产生 `status/FAILED`。`infer` 使用真实进程退出码判定成功与
失败；配准后端退出码非零时不会被误标记为成功。

### 本机一键运行

如果当前 ht_infer 版本支持 `run-local`，可以顺序执行全部阶段：

```bash
python -m ht_infer.cli run-local -c "$JOB_CONFIG"
```

### 单独重跑阶段

`infer` 和 `postprocess` 默认检查上一个阶段的状态标记。只有在确认输入及中间产物
已经存在、但标记文件丢失的恢复场景下，才使用：

```bash
python -m ht_infer.cli infer -c "$JOB_CONFIG" --no-require-marker
```

正常任务不要跳过标记检查，否则可能在 manifest 或匹配产物尚未完成时启动下游。

## 6. 三个阶段具体做什么

### preprocess

该阶段执行以下检查：

1. `input.img_a` 和 `input.img_b` 必须存在且为文件。
2. 配置了 `input.shp` 时，该文件必须存在。
3. 配置的 `algorithm.project_root` 或默认 `backend_project/` 必须是目录。
4. `algorithm.entrypoint` 必须存在，且解析后的路径仍位于工程根目录内。
5. 在 `metadata/manifest.json` 写入一项 `image_registration` 任务。

manifest 中会保留兼容字段 `tile_count: 1`，其含义是一项完整配准任务，不是一张
图像切片。插件不会生成 `tiles/`。

### infer

该阶段在以下目录运行后端：

```text
<job.workspace>/infer/registration/
```

等价命令大致为：

```bash
CUDA_VISIBLE_DEVICES=0 \
/path/to/multi-model-registration-env/bin/python \
  /workspace/adapter/ht_infer/algorithms/multi_model_registration/backend_project/main.py \
  --img-a-path /shared/data/reference.tif \
  --img-a-type AUTO \
  --img-b-path /shared/data/moving.tif \
  --img-b-type AUTO \
  --matcher-profile matchanything_roma \
  --output-dir /shared/ht_jobs/registration_001/infer/registration \
  --tile-size 672 \
  --batch-size 32
```

有 SHP、启用粗配准或只生成匹配点时，插件会分别增加：

```text
--shp-path <path>
--enable-coarse
--only-generate-matches
```

插件会额外写入：

```text
ht_infer_subprocess.log   子进程 stdout/stderr
ht_infer_process.json    命令、cwd、CUDA、耗时和退出码
```

### postprocess

完整配准时必须存在：

```text
matches_global.npz
output_<B影像文件名>
aligned_<SHP文件名>       # 仅配置 input.shp 时必须存在
```

当 `only_generate_matches=true` 时，只要求 `matches_global.npz`，不会强制要求最终
栅格或对齐后的 Shapefile。

插件不会再次执行几何变换，只负责校验和复制产物。Shapefile 发布时会复制同名的
`.shp`、`.shx`、`.dbf`、`.prj`、`.cpg` 等全部 sidecar 文件。

## 7. 输出目录

一次完整任务的关键目录如下：

```text
<job.workspace>/
├── metadata/
│   └── manifest.json
├── infer/
│   └── registration/
│       ├── config_snapshot.py
│       ├── matches_global.npz
│       ├── output_<B影像文件名>
│       ├── aligned_<SHP文件名>.*       # 可选
│       ├── vis_check_<时间戳>.jpg
│       ├── run_log_<时间戳>.txt
│       ├── ht_infer_subprocess.log
│       └── ht_infer_process.json
├── post/
│   ├── registered.tif
│   ├── matches_global.npz
│   ├── aligned_vector/                 # 可选
│   ├── visualization/                  # 可选
│   ├── config_snapshot.py
│   └── run_log.txt
├── metrics/
│   ├── preprocess.json
│   ├── infer.json
│   ├── postprocess.json
│   └── metrics.jsonl
└── status/
    ├── READY_FOR_INFER
    ├── READY_FOR_POSTPROCESS
    ├── DONE
    └── FAILED                          # 失败任务
```

`post/registered.tif` 是发布后的稳定名称，原始后端输出仍保留为
`infer/registration/output_<B影像文件名>`。

## 8. GPU 使用

`infer.cuda_id` 不会传给 `main.py` 参数，而是设置配准子进程的：

```bash
CUDA_VISIBLE_DEVICES=<cuda_id>
```

例如：

```json
{"infer": {"cuda_id": "1"}}
```

表示只让后端看到物理 GPU 1；在子进程内部它通常重新编号为逻辑 `cuda:0`。设置
`"auto"` 时不覆盖父进程已有的 `CUDA_VISIBLE_DEVICES`。

容器运行时还必须把 GPU 暴露给容器，例如 Docker 使用：

```bash
docker run --gpus all ...
```

如果容器本身只映射了一张 GPU，任务配置通常应使用 `cuda_id: "0"`。

## 9. Docker 挂载示例

容器内至少需要看到包含内置配准后端的 ht_infer、输入数据和任务工作目录：

```bash
docker run --rm --gpus all \
  -e PYTHONPATH=/workspace/adapter \
  -v /host/adapter:/workspace/adapter \
  -v /host/data:/shared/data:ro \
  -v /host/config:/shared/config:ro \
  -v /host/ht_jobs:/shared/ht_jobs \
  <image> \
  python -m ht_infer.cli run-local \
    -c /shared/config/registration_001.json
```

模型权重需要单独挂载，并将容器内路径写入 `infer.model_weight`。首次构建原生
扩展或下载缓存时，还需要给对应缓存目录提供写权限。

## 10. 常见问题

### `No module named ht_infer`

确认 `PYTHONPATH` 是 `/workspace/adapter`，且该目录下直接存在 `ht_infer/`。

### `module 'io' has no attribute 'open'`

通常是把 `/workspace/adapter/ht_infer` 错误加入了 `PYTHONPATH`。改为其父目录：

```bash
export PYTHONPATH=/workspace/adapter:${PYTHONPATH:-}
```

### 找不到 `ht_infer.algorithms.multi_model_registration`

确认插件目录已复制到目标 `ht_infer/algorithms/`，并确认
`ht_infer/algorithms/__init__.py` 已增加注册导入。

### 配置加载时报未知字段

目标 ht_infer schema 尚未允许本插件的双影像和工程路径字段。保留兼容用
`input.tif`，并在 schema 中放行第 4 节列出的扩展字段。

### `python_executable` 不存在或依赖缺失

使用配置中完全相同的解释器手动检查：

```bash
/path/to/python /workspace/adapter/ht_infer/algorithms/multi_model_registration/backend_project/main.py --help
```

如果该命令失败，先修复配准后端环境；ht_infer 环境可正常启动并不代表后端环境
已经包含 GDAL、PyTorch 和模型依赖。

### infer 失败但终端日志不完整

依次检查：

```text
<workspace>/infer/registration/ht_infer_process.json
<workspace>/infer/registration/ht_infer_subprocess.log
<workspace>/infer/registration/run_log_<时间戳>.txt
<workspace>/status/FAILED
```

`ht_infer_process.json` 中的 `return_code` 是后端真实退出码；`launch_error` 非空通常
表示解释器路径、工程目录或进程启动环境有问题。

### postprocess 报缺少结果

- 缺少 `matches_global.npz`：匹配阶段未成功完成。
- 缺少 `output_<B影像文件名>`：Warp 未完成，或任务错误地配置为完整配准。
- 缺少 `aligned_<SHP文件名>`：传入了 SHP，但矢量联动配准失败。
- 只需要匹配点时，将 `infer.only_generate_matches` 明确设为 `true`。

## 11. 最小验收清单

部署完成后至少确认：

1. 插件导入命令输出 `multi_model_registration`。
2. 配准解释器执行 `main.py --help` 成功。
3. `preprocess` 生成 `metadata/manifest.json` 和 `READY_FOR_INFER`。
4. `infer` 的 `ht_infer_process.json` 中 `return_code` 为 `0`。
5. 完整配准生成 `matches_global.npz` 和 `output_<B影像文件名>`。
6. `postprocess` 生成 `post/registered.tif` 和 `status/DONE`。
7. 配置 SHP 时，`post/aligned_vector/` 中包含完整 Shapefile 文件组。
