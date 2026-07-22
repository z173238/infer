from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def split_image_auto(
    tif_path: str | Path,
    file_base_name: str,
    tiles_dir: str | Path,
    size: int,
    slide: int,
    filter_zero: bool,
    split_info_path: str | Path,
) -> None:
    from cztools import tif_tools as tt

    Path(tiles_dir).mkdir(parents=True, exist_ok=True)
    tt.split_image_auto(
        str(tif_path),
        file_base_name,
        str(tiles_dir),
        size,
        slide,
        fiter_zero=filter_zero,
        path_save_split_info=str(split_info_path),
    )


def seg_inference_mask(
    config_path: str | Path,
    checkpoint_path: str | Path,
    image_dir: str | Path,
    result_dir: str | Path,
    cuda_id: str | int = "auto",
) -> None:
    """Run mmseg semantic segmentation.

    Preferred path uses ``cztools_infer.backends.mm.segmentor.mmseg_inference_mask``
    (the new inference library that replaced ``cztools.mm_tools``). The legacy
    ``cztools.mm_tools.seg_inference_mask`` is kept as a fallback for environments
    that still ship the old monolithic ``cztools`` package.
    """
    # PyTorch 2.6+ changed ``torch.load`` default to ``weights_only=True``,
    # which blocks legacy mmseg/mmengine checkpoints that pickle arbitrary
    # objects (e.g. numpy reconstructs, mmengine HistoryBuffer, ...).
    # Force ``weights_only=False`` so unpickling behaves like pre-2.6. This is
    # the documented short-term workaround for trusted checkpoints.
    import functools
    import torch
    if not getattr(torch.load, "_ht_infer_patched", False):
        _orig_torch_load = torch.load

        @functools.wraps(_orig_torch_load)
        def _torch_load_legacy(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_torch_load(*args, **kwargs)

        _torch_load_legacy._ht_infer_patched = True  # type: ignore[attr-defined]
        torch.load = _torch_load_legacy  # type: ignore[assignment]

    Path(result_dir).mkdir(parents=True, exist_ok=True)

    try:
        from cztools_infer.backends.mm.segmentor import mmseg_inference_mask

        mmseg_inference_mask(
            str(config_path),
            str(checkpoint_path),
            str(image_dir),
            str(result_dir),
            cuda_id=int(cuda_id) if str(cuda_id).isdigit() else 0,
        )
        return
    except ImportError:
        pass

    from cztools import mm_tools as mmt  # type: ignore

    mmt.seg_inference_mask(str(config_path), str(checkpoint_path), str(image_dir), str(result_dir), cuda_id)


def mask_2_shapefile(
    mask_dir: str | Path,
    split_info_path: str | Path,
    output_shp: str | Path,
    category_info: List[Dict[str, Any]],
    type_tif: bool = False,
    no_data_value: int | None = None,
) -> None:
    from cztools import tif_tools as tt

    Path(output_shp).parent.mkdir(parents=True, exist_ok=True)
    kwargs: Dict[str, Any] = {}
    if type_tif:
        kwargs["type_tif"] = type_tif
    if no_data_value is not None:
        kwargs["no_data_value"] = no_data_value
    tt.mask_2_shapefile(str(mask_dir), str(split_info_path), str(output_shp), category_info, **kwargs)


def merge_small_areas(input_shp: str | Path, output_shp: str | Path, threshold: int, thread_num: int = 16) -> None:
    from cztools import mask_tools as mt

    Path(output_shp).parent.mkdir(parents=True, exist_ok=True)
    mt.mergeSmallAreas(str(input_shp), str(output_shp), threshold, thread_num=thread_num)


def infer_yolov5_onnx(
    image_paths: List[str],
    model_path: str | Path,
    cuda_id: str | int = 0,
    batch_size: int = 1,
    providers: List[str] | None = None,
    overrides: Dict[str, Any] | None = None,
    show_progress: bool = True,
):
    """Run YOLOv5 ONNX tile detection through cztools_infer.

    ht_infer algorithms should use this adapter instead of importing
    cztools_infer concrete modules directly.
    """
    from cztools_infer import TileRequest
    from cztools_infer.onnx.yolov5 import infer_yolov5_onnx as _infer_yolov5_onnx

    model = Path(model_path)
    if model.suffix.lower() != ".onnx":
        raise ValueError(f"YOLOv5 detection in ht_infer requires an ONNX model, got: {model}")

    request = TileRequest(
        image_paths=[str(path) for path in image_paths],
        batch_size=int(batch_size),
        cuda_id=int(cuda_id) if str(cuda_id).isdigit() else 0,
        save_outputs=False,
        extra={"show_progress": show_progress},
    )
    return _infer_yolov5_onnx(
        request,
        model_path=str(model),
        providers=providers,
        overrides=overrides,
        show_progress=show_progress,
    )


def offset_tile_detections(
    detections: List[Dict[str, Any]],
    offset_x: float,
    offset_y: float,
    image_width: float | None = None,
    image_height: float | None = None,
    tile_id: str | None = None,
) -> List[Dict[str, Any]]:
    """Convert tile-local detection boxes to large-image pixel coordinates."""
    from cztools_infer.core.detection import offset_tile_detections as _offset_tile_detections

    return _offset_tile_detections(
        detections,
        offset_x=offset_x,
        offset_y=offset_y,
        image_width=image_width,
        image_height=image_height,
        tile_id=tile_id,
    )


def postprocess_tiled_detections(
    detections: List[Dict[str, Any]],
    nms_iou_threshold: float = 0.35,
    merge_distance_threshold: float = 50.0,
    class_aware_merge: bool = True,
) -> List[Dict[str, Any]]:
    """Run global NMS and near-box merge through cztools_infer."""
    from cztools_infer.core.detection import postprocess_tiled_detections as _postprocess_tiled_detections

    return _postprocess_tiled_detections(
        detections,
        nms_iou_threshold=nms_iou_threshold,
        merge_distance_threshold=merge_distance_threshold,
        class_aware_merge=class_aware_merge,
    )


def boxes_to_shapefile(
    detections: List[Dict[str, Any]],
    output_shp: str | Path,
    transform_gdal: List[float],
    crs_wkt: str | None,
    category_info: List[Dict[str, Any]],
) -> int:
    """Export pixel-coordinate detection boxes to Shapefile through cztools."""
    from cztools.vector_tools import boxes_to_shapefile as _boxes_to_shapefile

    return _boxes_to_shapefile(
        detections,
        output_shp,
        transform_gdal=transform_gdal,
        crs_wkt=crs_wkt,
        category_info=category_info,
    )
