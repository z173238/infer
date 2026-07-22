from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactPaths:
    workspace: Path
    input_dir: Path
    config_dir: Path
    tiles_dir: Path
    metadata_dir: Path
    infer_dir: Path
    masks_dir: Path
    probs_dir: Path
    raw_dir: Path
    post_dir: Path
    vis_dir: Path
    metrics_dir: Path
    status_dir: Path
    split_info: Path
    manifest: Path
    result_shp: Path
    result_tif: Path

    @classmethod
    def from_workspace(cls, workspace: str | Path) -> "ArtifactPaths":
        root = Path(workspace)
        return cls(
            workspace=root,
            input_dir=root / "input",
            config_dir=root / "config",
            tiles_dir=root / "tiles",
            metadata_dir=root / "metadata",
            infer_dir=root / "infer",
            masks_dir=root / "infer" / "masks",
            probs_dir=root / "infer" / "probs",
            raw_dir=root / "infer" / "raw",
            post_dir=root / "post",
            vis_dir=root / "post" / "vis",
            metrics_dir=root / "metrics",
            status_dir=root / "status",
            split_info=root / "metadata" / "split_info.json",
            manifest=root / "metadata" / "manifest.json",
            result_shp=root / "post" / "result.shp",
            result_tif=root / "post" / "result.tif",
        )

    def ensure_base_dirs(self) -> None:
        for path in (
            self.workspace,
            self.input_dir,
            self.config_dir,
            self.tiles_dir,
            self.metadata_dir,
            self.infer_dir,
            self.masks_dir,
            self.probs_dir,
            self.raw_dir,
            self.post_dir,
            self.vis_dir,
            self.metrics_dir,
            self.status_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
