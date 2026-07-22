# garbage_seg（堆放垃圾 / 固废分割）

新框架 `ht_infer` 下的堆放垃圾（固废）语义分割插件，迁移自旧框架
`ht_apply/ht_apply/land_cover_segmentation/mtp_gabage_seg_helper.py`。

注：需要cztool_infer:http://gitlab.htwisdom.local/luoshiyong/cztools_infer.git

## 镜像


    harborai.htwisdom.local/algorithm_prod/gabage:v0.1.0     #镜像
 

## 1. 相关文件

    ht_infer/algorithms/garbage_seg/algorithm.py     算法实现（preprocess / infer / postprocess）
    ht_infer/algorithms/garbage_seg/categories.py    类别定义（单类别「堆放垃圾」id=1）
    ht_infer/algorithms/garbage_seg/garbage_seg.json  配置文件示例

## 2. 与旧算法的对应关系

| 旧 `mtp_gabage_seg_helper.py`            | 新 `garbage_seg`                                   |
| ---------------------------------------- | -------------------------------------------------- |
| `size=512, slide=384`                    | `tiling.size / tiling.slide`（默认 512/384）        |
| `CATEGORY_INFO`（堆放垃圾 id=1）         | `categories.py` 的 `CATEGORY_INFO`                 |
| `remain_ids=[1]`                         | `postprocess.remain_ids`                            |
| `/workspace/ai/<aiName>`（权重+同名.py） | `algorithm.config` / `algorithm.checkpoint` |
| `split_tif()`                            | `preprocess()`                                      |
| `inference()`                            | `infer()`                                           |
| `mask_2_shp()` + `fix_shp_class()`       | `postprocess()`（mask→shp→修正 class_name）         |
| `filter_area(min_area_m2)`               | `postprocess.min_area_m2`（测地面积过滤）           |
| `--minArea`                              | `postprocess.min_area_m2`                           |

## 3. 关键配置字段

- `tiling.size / slide`：默认 512 / 384，需与训练分辨率一致。
- `algorithm.config` / `algorithm.checkpoint`：mmseg config `.py` 与权重 `.pth`
  （也可分别用环境变量 `GARBAGE_SEG_CFG` / `GARBAGE_SEG_CKPT` 提供）。
- `postprocess.min_area_m2`：最小面积阈值（平方米，测地面积，WGS84 椭球）。
  旧默认 `100`；设为 `0` 或 `null` 可关闭面积过滤。
- `postprocess.output_shp`：最终矢量输出路径。
- `postprocess.save_vis` / `max_vis`：是否保存推理可视化 PNG。
- `postprocess.merge_small_polygon`：可选的小面合并。

> 面积过滤沿用旧行为：矢量结果假定为经纬度（EPSG:4326），用 `pyproj.Geod`
> 计算真实平方米面积。若你的影像投影不是经纬度，可通过
> `postprocess.area_filter_crs` 调整（设为 `null` 则不强制覆盖 CRS）。

## 4. 运行（单机调试）

```bash
export PYTHONPATH=/workspace/adapter:/workspace:$PYTHONPATH
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# 三阶段分别运行
python -m ht_infer.cli preprocess  -c ht_infer/algorithms/garbage_seg/garbage_seg.json
python -m ht_infer.cli infer       -c ht_infer/algorithms/garbage_seg/garbage_seg.json
python -m ht_infer.cli postprocess -c ht_infer/algorithms/garbage_seg/garbage_seg.json

# 或单机一键（require_markers=False）
python -m ht_infer.cli run-local   -c ht_infer/algorithms/garbage_seg/garbage_seg.json
```

## 5. 结果校验

```bash
WS=/workspace/processed/garbage_seg_001/899420965652398144
ls $WS/tiles | wc -l                 # 切片数
ls $WS/infer/masks | wc -l           # mask 数（应等于 tile_count）
cat $WS/metrics/postprocess.json     # feature_count / area_filter
ls $WS/status/                       # 应有 READY_FOR_INFER / READY_FOR_POSTPROCESS / DONE
```
