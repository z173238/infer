from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def build_tile_manifest(tiles_dir: str | Path, output_path: str | Path) -> Dict[str, Any]:
    tiles_root = Path(tiles_dir)
    tiles: List[Dict[str, Any]] = []
    for path in sorted(tiles_root.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            tiles.append({"id": path.stem, "path": str(path)})
    manifest = {"tile_count": len(tiles), "tiles": tiles}
    Path(output_path).write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def load_manifest(path: str | Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
