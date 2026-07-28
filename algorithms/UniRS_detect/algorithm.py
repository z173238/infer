"""Three-stage implementation of the remote-sensing detection engine.

Adapted for the ht_infer / sicau_infer framework. Supports optical (HBB/OBB/Mask)
and SAR (HBB) detection through a single SM3Det checkpoint.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ht_infer.adapters.cztools_adapter import (
    merge_small_areas,
    split_image_auto,
)
from ht_infer.algorithms.UniRS_detect.runtime.sm3det_adapter import (
    merge_tile_results,
    run_tile_inference,
)
from ht_infer.algorithms.base import Algorithm
from ht_infer.algorithms.UniRS_detect.categories import (
    CATEGORY_INFO,
)
from ht_infer.core.registry import register_algorithm
from ht_infer.io.manifest import build_tile_manifest, load_manifest

ALGORITHM_NAME = "UniRS_detect"
DISPLAY_NAME = "UniRS_detect"


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _load_categories(path) -> list[dict]:
    category_path = Path(path).expanduser().resolve()
    if not category_path.is_file():
        raise FileNotFoundError(f"category table not found: {category_path}")
    if category_path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required for a YAML category table"
            ) from exc
        payload = yaml.safe_load(category_path.read_text(encoding="utf-8"))
    else:
        payload = json.loads(category_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("categories")
    if not isinstance(payload, list) or not all(
        isinstance(item, dict) and "id" in item for item in payload
    ):
        raise ValueError("category table must be a list of objects with id")
    return payload


def _read_split_info(path: Path) -> dict:
    """Read split_info.json and return key metadata fields."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "source_width": int(payload.get("source_width", 0)),
        "source_height": int(payload.get("source_height", 0)),
        "tile_size": int(payload.get("tile_size", 0)),
        "tile_slide": int(payload.get("tile_slide", 0)),
    }


class UniRSDetectAlgorithm(Algorithm):
    """SM3Det-backed optical and SAR detection with optical masks.

    Unified remote sensing object detection engine supporting:
    - Optical: HBB, OBB, and instance masks
    - SAR: HBB only
    - DIOR 20-class fine-tuned optical detection

    The single checkpoint contains both optical and SAR heads.
    """

    name = ALGORITHM_NAME
    display_name = DISPLAY_NAME

    def preprocess(self, context, metrics) -> None:
        """Split large TIF into fixed-size tiles.

        Uses rasterio-based tiling with configurable size/slide/overlap.
        Produces tiles/, split_info.json, and manifest.json.
        """
        tiling = context.section("tiling")
        tile_size = int(tiling.get("size", 800))
        tile_slide = int(tiling.get("slide", 600))

        split_image_auto(
            tif_path=context.source_tif,
            file_base_name=context.file_base_name,
            tiles_dir=context.artifacts.tiles_dir,
            size=tile_size,
            slide=tile_slide,
            filter_zero=bool(tiling.get("filter_zero", True)),
            split_info_path=context.artifacts.split_info,
        )

        manifest = build_tile_manifest(
            context.artifacts.tiles_dir,
            context.artifacts.manifest,
            prefix=f"{context.file_base_name}__",
        )
        if int(manifest["tile_count"]) < 1:
            raise RuntimeError("preprocess generated no non-empty tiles")

        # Read split_info from file (compatible with both cztools and rasterio backends)
        split_meta = _read_split_info(context.artifacts.split_info)

        metrics.values.update(
            {
                "display_name": self.display_name,
                "source_width": split_meta["source_width"],
                "source_height": split_meta["source_height"],
                "tile_size": split_meta["tile_size"],
                "tile_slide": split_meta["tile_slide"],
                "tile_count": int(manifest["tile_count"]),
                "tiles_dir": str(context.artifacts.tiles_dir),
                "split_info": str(context.artifacts.split_info),
                "manifest": str(context.artifacts.manifest),
            }
        )

    def infer(self, context, metrics) -> None:
        """GPU inference: run SM3Det on every tile.

        Loads the SM3Det engine once and iterates over manifest tiles.
        Produces per-tile JSON detections and instance-mask PNGs.
        """
        algorithm = context.section("algorithm")
        infer = context.section("infer")

        # project_root: where engine.py and SM3Det live.
        # Falls back to the bundled runtime engine if not specified.
        project_root = (
            algorithm.get("project_root")
            or os.getenv("GENERAL_RSOD_PROJECT_ROOT")
            or None  # sm3det_adapter will fall back to bundled engine
        )

        checkpoint = (
            algorithm.get("checkpoint")
            or os.getenv("GENERAL_RSOD_CHECKPOINT")
        )
        if not checkpoint:
            raise ValueError(
                "algorithm.checkpoint or GENERAL_RSOD_CHECKPOINT is required"
            )

        modality = str(infer.get("modality", "optical")).lower()
        if modality not in {"optical", "sar"}:
            raise ValueError(
                "infer.modality must be optical or sar; infrared is out of scope"
            )

        default_tasks = ["hbb"] if modality == "sar" else [
            "hbb",
            "obb",
            "mask",
        ]
        tasks = infer.get("tasks", default_tasks)
        if (
            not isinstance(tasks, (list, tuple))
            or not tasks
            or not all(isinstance(task, str) for task in tasks)
        ):
            raise ValueError("infer.tasks must be a non-empty string list")
        if modality == "sar" and any(
            task in {"obb", "mask"} for task in tasks
        ):
            raise ValueError("SAR acceptance scope supports HBB only")

        manifest = load_manifest(context.artifacts.manifest)
        result = run_tile_inference(
            project_root=project_root,
            checkpoint=checkpoint,
            manifest=manifest,
            raw_dir=context.artifacts.raw_dir,
            masks_dir=context.artifacts.masks_dir,
            cuda_id=infer.get("cuda_id", "0"),
            modality=modality,
            tasks=list(tasks),
            score_threshold=float(infer.get("score_threshold", 0.3)),
            mask_threshold=float(infer.get("mask_threshold", 0.5)),
            max_masks=int(infer.get("max_masks", 100)),
            profile=str(infer.get("profile", "official")),
        )
        metrics.values.update(
            {
                "display_name": self.display_name,
                "checkpoint": str(Path(checkpoint).expanduser().resolve()),
                "modality": modality,
                "tasks": list(tasks),
                **result,
            }
        )

    def postprocess(self, context, metrics) -> None:
        """CPU postprocessing: merge tile results, apply NMS, write vector output.

        Combines per-tile JSON detections into a single georeferenced vector file
        (Shapefile or GeoJSON). Supports class-aware NMS and optional small-polygon
        merging.
        """
        post_cfg = context.section("postprocess")
        manifest = load_manifest(context.artifacts.manifest)
        external_categories = context.section("algorithm").get("categories")
        all_categories = (
            _load_categories(external_categories)
            if external_categories
            else CATEGORY_INFO
        )
        output = Path(
            post_cfg.get("output_shp")
            or post_cfg.get("output_vector")
            or context.artifacts.result_shp
        ).expanduser().resolve()

        remain_ids = post_cfg.get("remain_ids")
        if remain_ids is None:
            modality = str(
                context.section("infer").get("modality", "optical")
            ).lower()
            remain_ids = [
                item["id"]
                for item in all_categories
                if item.get("modality") in {None, modality}
            ]
        allowed_ids = {int(item) for item in remain_ids}
        category_info = [
            item
            for item in all_categories
            if int(item["id"]) in allowed_ids
        ]

        result = merge_tile_results(
            manifest=manifest,
            split_info=context.artifacts.split_info,
            raw_dir=context.artifacts.raw_dir,
            source_tif=context.source_tif,
            output_path=output,
            remain_ids=remain_ids,
            nms_iou=float(post_cfg.get("nms_iou", 0.3)),
        )

        categories_path = context.artifacts.post_dir / "categories.json"
        _write_json(
            categories_path,
            category_info,
        )

        merge_config = post_cfg.get("merge_small_polygon") or {}
        if isinstance(merge_config, bool):
            merge_enabled = merge_config
            merge_config = {}
        else:
            merge_enabled = bool(merge_config.get("enabled", False))
        if merge_enabled:
            if output.suffix.lower() != ".shp":
                raise ValueError(
                    "merge_small_polygon requires a Shapefile output"
                )
            merged = output.with_name(f"{output.stem}_merged.shp")
            merge_small_areas(
                output,
                merged,
                threshold=int(
                    merge_config.get(
                        "threshold",
                        post_cfg.get("small_polygon_threshold", 50),
                    )
                ),
                thread_num=int(
                    merge_config.get(
                        "threads", post_cfg.get("thread_num", 16)
                    )
                ),
            )
            result["merged_output_vector"] = str(merged)

        metrics.values.update(
            {
                "display_name": self.display_name,
                "remain_ids": list(map(int, remain_ids)),
                "category_count": len(category_info),
                "categories": str(categories_path),
                "masks_dir": str(context.artifacts.masks_dir),
                "split_info": str(context.artifacts.split_info),
                "output_shp": (
                    str(output)
                    if output.suffix.lower() == ".shp"
                    else None
                ),
                **result,
            }
        )


register_algorithm(ALGORITHM_NAME, UniRSDetectAlgorithm)
