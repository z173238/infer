# Three-stage job configuration

Copy the required algorithm JSON to `/shared/config/my_job.json` on the GPU host,
then set its input GeoTIFF, checkpoint, and workspace paths. Run it from the
repository root with:

```bash
python -m ht_infer.cli preprocess -c /shared/config/my_job.json
python -m ht_infer.cli infer -c /shared/config/my_job.json
python -m ht_infer.cli postprocess -c /shared/config/my_job.json
python -m ht_infer.cli run-local -c /shared/config/my_job.json
```

Available examples:

- `greenhouse_seg.json`
- `UniRS_detect.json`
- `windtank_detect.json`
