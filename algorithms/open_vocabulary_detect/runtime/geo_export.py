"""Export object detections as georeferenced ESRI Shapefiles."""

import os
import warnings
from pathlib import Path


def _signed_area(ring):
    return 0.5 * sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(ring, ring[1:])
    )


def _clockwise(ring):
    """Return a closed clockwise ring as required for Shapefile exteriors."""
    if ring[0] != ring[-1]:
        ring = [*ring, ring[0]]
    if _signed_area(ring) > 0:
        ring = list(reversed(ring))
    return ring


def bbox_to_polygon(bbox, transform=None):
    """Convert an xyxy pixel box to a polygon in pixel or map coordinates."""
    x1, y1, x2, y2 = (float(value) for value in bbox)
    corners = [
        (x1, y1), (x1, y2), (x2, y2), (x2, y1), (x1, y1),
    ]
    if transform is not None:
        corners = [transform * point for point in corners]
    return _clockwise(corners)


def _read_georeference(image_path):
    try:
        import rasterio
        from rasterio.errors import NotGeoreferencedWarning
    except ImportError as exc:
        raise RuntimeError(
            "Shapefile export requires rasterio. Install it with `pip install rasterio`."
        ) from exc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        dataset = rasterio.open(image_path)
    with dataset:
        if dataset.crs is None:
            return None, None
        return dataset.transform, dataset.crs


def export_detections_to_shapefile(
    image_path, output_path, boxes, scores, labels
):
    """Write detection boxes and attributes to an ESRI Shapefile."""
    try:
        import shapefile
    except ImportError as exc:
        raise RuntimeError(
            "Shapefile export requires pyshp. Install it with `pip install pyshp`."
        ) from exc

    output_path = Path(output_path).with_suffix(".shp")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base_path = str(output_path.with_suffix(""))
    transform, crs = _read_georeference(image_path)

    writer = shapefile.Writer(
        base_path, shapeType=shapefile.POLYGON, encoding="utf-8"
    )
    writer.autoBalance = 1
    writer.field("det_id", "N", size=10, decimal=0)
    writer.field("label", "C", size=80)
    writer.field("score", "F", size=12, decimal=6)
    writer.field("xmin_px", "F", size=18, decimal=3)
    writer.field("ymin_px", "F", size=18, decimal=3)
    writer.field("xmax_px", "F", size=18, decimal=3)
    writer.field("ymax_px", "F", size=18, decimal=3)
    writer.field("source", "C", size=254)

    source_name = os.path.basename(image_path)
    for det_id, (box, score, label) in enumerate(
        zip(boxes, scores, labels), start=1
    ):
        x1, y1, x2, y2 = (float(value) for value in box)
        writer.poly([bbox_to_polygon(box, transform)])
        writer.record(
            det_id, str(label).strip(), float(score),
            x1, y1, x2, y2, source_name,
        )
    writer.close()

    output_path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")
    if crs is not None:
        output_path.with_suffix(".prj").write_text(
            crs.to_wkt(version="WKT1_ESRI"), encoding="utf-8"
        )

    coordinate_mode = (
        f"geographic/projected coordinates ({crs})"
        if crs
        else "pixel coordinates (source image has no CRS)"
    )
    return str(output_path), coordinate_mode
