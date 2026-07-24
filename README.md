
# ht_infer

`ht_infer` is a first-version inference framework for splitting CPU preprocessing,
GPU inference, and CPU postprocessing across machines through a shared filesystem.

## Job Flow

```text
CPU: python -m ht_infer.cli preprocess  -c /shared/config/my_job.json
GPU: python -m ht_infer.cli infer       -c /shared/config/my_job.json
CPU: python -m ht_infer.cli postprocess -c /shared/config/my_job.json
```


```bash
python -m ht_infer.cli run-local -c /shared/config/my_job.json
```

Ready-to-edit JSON examples are provided for both integrated algorithms:

- `config/jobs/greenhouse_seg.json`
- `config/jobs/windtank_detect.json`

`greenhouse_seg` performs greenhouse semantic segmentation. `windtank_detect`
performs YOLO-OBB detection for wind turbines and storage tanks.

## Shared Workspace

Each job writes a deterministic directory structure:

```text
workspace/
  tiles/
  metadata/split_info.json
  metadata/manifest.json
  infer/masks/
  post/result.shp
  metrics/preprocess.json
  metrics/infer.json
  metrics/postprocess.json
  metrics/metrics.jsonl
  status/READY_FOR_INFER
  status/READY_FOR_POSTPROCESS
  status/DONE
```

## First Algorithm

The first plugin is `dw_seg_19c`. It reuses existing `cztools` capabilities:

- `tif_tools.split_image_auto` for CPU tiling
- `mm_tools.seg_inference_mask` for GPU semantic segmentation
- `tif_tools.mask_2_shapefile` for CPU vectorization
- `mask_tools.mergeSmallAreas` for optional small polygon merge

The framework core does not import `cztools`, `torch`, or `mmseg` directly.
Those dependencies are isolated behind adapters and algorithm plugins.

## Metrics

`infer.json` records `tile_count`, `mask_count`, `gpu_infer_seconds`, and `tile_fps`.
End-to-end wall time is recorded per stage in each metrics file.
