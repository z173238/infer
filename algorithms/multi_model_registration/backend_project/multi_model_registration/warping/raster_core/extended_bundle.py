"""TRI 扩展边缘条带与 VRT Bundle 事务。"""

import os
import json
import shutil
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from multi_model_registration.common.geospatial import projections_match
from .gdal_runtime import gdal
from .contracts import WarpModelError
from .gdal_warp import warp_with_geocoords
from .publication import (
    _RASTER_SIDECAR_SUFFIXES,
    _fsync_directory,
    _fsync_file,
    _raster_sample_points,
    _required_raster_multiband_read,
    _validate_completed_raster,
    _write_json_durable,
)

def _extended_bundle_path(output_path):
    output_path = Path(output_path)
    return output_path.with_name(f"{output_path.stem}_registered")

def _cleanup_stale_bundle_partials(output_path):
    final_dir = _extended_bundle_path(output_path)
    prefix = f".{final_dir.name}.partial-"
    for candidate in final_dir.parent.glob(f"{prefix}*"):
        if candidate.is_dir():
            shutil.rmtree(candidate)

def _bundle_journal_path(final_dir):
    final_dir = Path(final_dir)
    return final_dir.with_name(f".{final_dir.name}.bundle.journal.json")

def _recover_extended_bundle(output_path):
    final_dir = _extended_bundle_path(output_path)
    journal_path = _bundle_journal_path(final_dir)
    if not journal_path.exists():
        return
    with open(journal_path, "r", encoding="utf-8") as handle:
        journal = json.load(handle)
    if not isinstance(journal, dict) or journal.get("version") != 1:
        raise RuntimeError(f"Extended bundle journal is invalid: {journal_path}")
    recorded_final = Path(journal.get("final_dir", ""))
    temp_dir = Path(journal.get("temp_dir", ""))
    backup_dir = Path(journal.get("backup_dir", ""))
    if recorded_final.resolve() != final_dir.resolve():
        raise RuntimeError("Extended bundle journal target does not match")
    expected_temp = f".{final_dir.name}.partial-"
    expected_backup = f".{final_dir.name}.backup-"
    for path, prefix in ((temp_dir, expected_temp), (backup_dir, expected_backup)):
        if (
            path.parent.resolve() != final_dir.parent.resolve()
            or not path.name.startswith(prefix)
        ):
            raise RuntimeError("Extended bundle journal contains an unsafe path")
    state = journal.get("state")
    if state == "prepared":
        # The old published directory may not have moved yet. Preserve it when
        # no backup exists; if the move completed before the journal update,
        # restore the recorded backup.
        if backup_dir.exists():
            if final_dir.exists():
                shutil.rmtree(final_dir)
            os.replace(backup_dir, final_dir)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        print(f"[Warper Bundle] Recovered interrupted publish: {final_dir}")
    elif state == "backed_up":
        if final_dir.exists():
            shutil.rmtree(final_dir)
        if backup_dir.exists():
            os.replace(backup_dir, final_dir)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        print(f"[Warper Bundle] Recovered interrupted publish: {final_dir}")
    elif state == "committed":
        if not final_dir.is_dir():
            raise RuntimeError("Committed extended bundle is missing")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
    else:
        raise RuntimeError(f"Extended bundle journal has invalid state: {state!r}")
    journal_path.unlink(missing_ok=True)
    _fsync_directory(final_dir.parent)

def _write_relative_vrt(path, spec, sources, width, height, geotransform):
    root = ET.Element(
        "VRTDataset",
        rasterXSize=str(int(width)),
        rasterYSize=str(int(height)),
    )
    srs = ET.SubElement(root, "SRS")
    srs.text = spec.projection or ""
    geo = ET.SubElement(root, "GeoTransform")
    geo.text = ", ".join(f"{float(value):.17g}" for value in geotransform)
    data_type = gdal.GetDataTypeName(int(spec.dtype))
    for band_index in range(1, int(spec.bands) + 1):
        vrt_band = ET.SubElement(
            root,
            "VRTRasterBand",
            dataType=data_type,
            band=str(band_index),
        )
        nodata = spec.nodata[band_index - 1]
        if spec.color_interpretations:
            color_name = gdal.GetColorInterpretationName(
                int(spec.color_interpretations[band_index - 1])
            )
            if color_name and color_name.lower() != "undefined":
                ET.SubElement(vrt_band, "ColorInterp").text = color_name
        if nodata is not None:
            ET.SubElement(vrt_band, "NoDataValue").text = str(nodata)
        for source in sources:
            simple = ET.SubElement(vrt_band, "SimpleSource")
            filename = ET.SubElement(
                simple, "SourceFilename", relativeToVRT="1"
            )
            filename.text = source["filename"]
            ET.SubElement(simple, "SourceBand").text = str(band_index)
            ET.SubElement(
                simple,
                "SrcRect",
                xOff="0",
                yOff="0",
                xSize=str(source["width"]),
                ySize=str(source["height"]),
            )
            ET.SubElement(
                simple,
                "DstRect",
                xOff=str(source["xoff"]),
                yOff=str(source["yoff"]),
                xSize=str(source["width"]),
                ySize=str(source["height"]),
            )
    xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    with open(path, "wb") as handle:
        handle.write(xml)
        handle.flush()
        os.fsync(handle.fileno())

def _validate_extended_vrt(vrt_path, core_path, core_spec, contract):
    padding = contract["output_lattice"]["padding_output_pixels"]
    expected_width = int(contract["output_lattice"]["extended_width"])
    expected_height = int(contract["output_lattice"]["extended_height"])
    vrt = gdal.Open(str(vrt_path), gdal.GA_ReadOnly)
    core = gdal.Open(str(core_path), gdal.GA_ReadOnly)
    if vrt is None or core is None:
        raise RuntimeError("Cannot open extended VRT/core for verification")
    try:
        if (vrt.RasterXSize, vrt.RasterYSize, vrt.RasterCount) != (
            expected_width,
            expected_height,
            core_spec.bands,
        ):
            raise RuntimeError("Extended VRT shape does not match bounds contract")
        if core_spec.projection and not projections_match(
            vrt.GetProjection(), core_spec.projection
        ):
            raise RuntimeError("Extended VRT CRS does not match core")
        if core_spec.color_interpretations:
            vrt_colors = tuple(
                int(vrt.GetRasterBand(index).GetColorInterpretation())
                for index in range(1, vrt.RasterCount + 1)
            )
            if vrt_colors != core_spec.color_interpretations:
                raise RuntimeError("Extended VRT color interpretation differs")
        core_gt = core.GetGeoTransform()
        expected_gt = (
            core_gt[0] - padding["left"] * core_gt[1]
            - padding["top"] * core_gt[2],
            core_gt[1],
            core_gt[2],
            core_gt[3] - padding["left"] * core_gt[4]
            - padding["top"] * core_gt[5],
            core_gt[4],
            core_gt[5],
        )
        if not np.allclose(
            vrt.GetGeoTransform(), expected_gt, rtol=1e-12, atol=1e-9
        ):
            raise RuntimeError("Extended VRT GeoTransform is misaligned")
        for xoff, yoff in _raster_sample_points(
            core_spec.width, core_spec.height, include_edges=True
        ):
            core_values = _required_raster_multiband_read(
                core,
                core_spec.bands,
                xoff,
                yoff,
                1,
                1,
                "bundle core sample",
            )
            vrt_values = _required_raster_multiband_read(
                vrt,
                core_spec.bands,
                xoff + padding["left"],
                yoff + padding["top"],
                1,
                1,
                "bundle VRT core sample",
            )
            if not np.array_equal(core_values, vrt_values):
                raise RuntimeError("Extended VRT changed a core pixel")
        tree = ET.parse(vrt_path)
        filenames = tree.findall(".//SourceFilename")
        if not filenames:
            raise RuntimeError("Extended VRT has no sources")
        for filename in filenames:
            if filename.get("relativeToVRT") != "1":
                raise RuntimeError("Extended VRT contains a non-relative source")
            source_text = filename.text or ""
            if Path(source_text).is_absolute() or ".." in Path(source_text).parts:
                raise RuntimeError("Extended VRT contains an unsafe source path")
            source_path = Path(vrt_path).parent / source_text
            source = gdal.Open(str(source_path), gdal.GA_ReadOnly)
            if source is None:
                raise RuntimeError(f"Cannot open extended source: {source_text}")
            try:
                source_entry = next(
                    item for item in tree.findall(".//SimpleSource")
                    if item.findtext("SourceFilename") == source_text
                )
                dst = source_entry.find("DstRect")
                xoff = int(dst.get("xOff"))
                yoff = int(dst.get("yOff"))
                sample_x = max(0, source.RasterXSize // 2)
                sample_y = max(0, source.RasterYSize // 2)
                source_values = _required_raster_multiband_read(
                    source,
                    core_spec.bands,
                    sample_x,
                    sample_y,
                    1,
                    1,
                    f"bundle source {source_text}",
                )
                vrt_values = _required_raster_multiband_read(
                    vrt,
                    core_spec.bands,
                    xoff + sample_x,
                    yoff + sample_y,
                    1,
                    1,
                    f"bundle VRT source {source_text}",
                )
                if not np.array_equal(source_values, vrt_values):
                    raise RuntimeError(
                        f"Extended VRT changed source pixels for {source_text}"
                    )
            finally:
                source = None
    finally:
        vrt = None
        core = None

def _publish_extended_bundle(temp_dir, final_dir):
    temp_dir = Path(temp_dir)
    final_dir = Path(final_dir)
    backup_dir = final_dir.with_name(
        f".{final_dir.name}.backup-{uuid.uuid4().hex}"
    )
    journal_path = _bundle_journal_path(final_dir)
    if not temp_dir.is_dir():
        raise RuntimeError("Extended bundle partial directory is missing")
    journal = {
        "version": 1,
        "state": "prepared",
        "final_dir": str(final_dir),
        "temp_dir": str(temp_dir),
        "backup_dir": str(backup_dir),
    }
    _write_json_durable(journal_path, journal)
    try:
        if final_dir.exists():
            os.replace(final_dir, backup_dir)
        _fsync_directory(final_dir.parent)
        journal["state"] = "backed_up"
        _write_json_durable(journal_path, journal)
        os.replace(temp_dir, final_dir)
        _fsync_directory(final_dir.parent)
        journal["state"] = "committed"
        _write_json_durable(journal_path, journal)
    except Exception:
        if final_dir.exists():
            shutil.rmtree(final_dir)
        if backup_dir.exists():
            os.replace(backup_dir, final_dir)
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        journal_path.unlink(missing_ok=True)
        _fsync_directory(final_dir.parent)
        raise
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    journal_path.unlink(missing_ok=True)
    _fsync_directory(final_dir.parent)

def _remove_published_extended_bundle(output_path):
    final_dir = _extended_bundle_path(output_path)
    if final_dir.exists():
        shutil.rmtree(final_dir)
        _fsync_directory(final_dir.parent)

def _build_extended_tri_bundle(
    final_path,
    core_spec,
    *,
    src_path,
    img_ref,
    matches_src,
    matches_ref,
    target_points,
    ref_gt,
    ref_proj,
    adaptive_sampling,
    runtime_config,
    runtime_device,
):
    contract = core_spec.bounds_contract
    if contract is None or not contract["exact_mesh_exceeds_canonical"]:
        return None
    if core_spec.mask_flags and any(
        value != int(getattr(gdal, "GMF_ALL_VALID", 1))
        for value in core_spec.mask_flags
    ):
        raise WarpModelError(
            "Extended TRI bundle currently requires an all-valid core mask"
        )
    final_dir = _extended_bundle_path(final_path)
    temp_dir = final_dir.with_name(
        f".{final_dir.name}.partial-{uuid.uuid4().hex}"
    )
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    temp_dir.mkdir()
    padding = contract["output_lattice"]["padding_output_pixels"]
    core_width = int(core_spec.width)
    core_height = int(core_spec.height)
    extended_width = int(contract["output_lattice"]["extended_width"])
    extended_height = int(contract["output_lattice"]["extended_height"])
    sources = []
    core_name = "core.tif"
    core_path = temp_dir / core_name
    try:
        os.link(final_path, core_path)
        for suffix in _RASTER_SIDECAR_SUFFIXES:
            source_sidecar = Path(f"{final_path}{suffix}")
            if not source_sidecar.exists():
                continue
            target_sidecar = Path(f"{core_path}{suffix}")
            os.link(source_sidecar, target_sidecar)
    except OSError as exc:
        shutil.rmtree(temp_dir)
        raise RuntimeError(
            "Extended bundle requires same-filesystem hard links for the core family"
        ) from exc
    sources.append(
        {
            "filename": core_name,
            "width": core_width,
            "height": core_height,
            "xoff": padding["left"],
            "yoff": padding["top"],
        }
    )
    strip_specs = (
        ("edge_top.tif", -padding["left"], -padding["top"], extended_width, padding["top"], 0, 0),
        ("edge_bottom.tif", -padding["left"], core_height, extended_width, padding["bottom"], 0, padding["top"] + core_height),
        ("edge_left.tif", -padding["left"], 0, padding["left"], core_height, 0, padding["top"]),
        ("edge_right.tif", core_width, 0, padding["right"], core_height, padding["left"] + core_width, padding["top"]),
    )
    try:
        for name, lattice_x, lattice_y, width, height, xoff, yoff in strip_specs:
            if width <= 0 or height <= 0:
                continue
            path = temp_dir / name
            edge_spec = warp_with_geocoords(
                src_path=src_path,
                img_ref=img_ref,
                matches_src=matches_src,
                matches_ref=matches_ref,
                output_path=str(path),
                tp_count=target_points,
                ref_gt=ref_gt,
                ref_proj=ref_proj,
                is_adaptive=adaptive_sampling,
                warp_method="TRI",
                runtime_config=runtime_config,
                runtime_device=runtime_device,
                tri_output_lattice_window=(lattice_x, lattice_y, width, height),
            )
            if edge_spec.warp_model_fingerprint != core_spec.warp_model_fingerprint:
                raise WarpModelError(
                    f"Extended edge {name} used a different TRI mesh than core"
                )
            _validate_completed_raster(path, edge_spec)
            sources.append(
                {
                    "filename": name,
                    "width": width,
                    "height": height,
                    "xoff": xoff,
                    "yoff": yoff,
                }
            )
        core_gt = core_spec.geotransform
        extended_gt = (
            core_gt[0] - padding["left"] * core_gt[1]
            - padding["top"] * core_gt[2],
            core_gt[1],
            core_gt[2],
            core_gt[3] - padding["left"] * core_gt[4]
            - padding["top"] * core_gt[5],
            core_gt[4],
            core_gt[5],
        )
        vrt_path = temp_dir / "result.vrt"
        _write_relative_vrt(
            vrt_path,
            core_spec,
            sources,
            extended_width,
            extended_height,
            extended_gt,
        )
        manifest = dict(contract)
        manifest.update(
            {
                "product": "core_plus_edge_strips_vrt",
                "core_compatibility_path": str(Path(final_path).name),
                "vrt": "result.vrt",
                "sources": [source["filename"] for source in sources],
                "warp_model_fingerprint": core_spec.warp_model_fingerprint,
            }
        )
        _write_json_durable(temp_dir / "manifest.json", manifest)
        _write_json_durable(temp_dir / "output_bounds.json", contract)
        _validate_extended_vrt(vrt_path, core_path, core_spec, contract)
        for member in temp_dir.iterdir():
            _fsync_file(member)
        _fsync_directory(temp_dir)
        _publish_extended_bundle(temp_dir, final_dir)
        published_core = final_dir / core_name
        if not os.path.samefile(final_path, published_core):
            _remove_published_extended_bundle(final_path)
            raise RuntimeError("Published bundle core is not the compatibility core")
        print(f"[Warper Bundle] Extended VRT atomically published: {final_dir}")
        return final_dir
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        raise
