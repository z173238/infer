"""ht_infer adapter for the standalone Multi-Model Registration pipeline."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol


class _ArtifactPathsProtocol(Protocol):
    manifest: Path
    post_dir: Path


class _JobContextProtocol(Protocol):
    artifacts: _ArtifactPathsProtocol

    def section(self, name: str) -> Dict[str, Any]: ...


class _StageMetricsProtocol(Protocol):
    values: Dict[str, Any]


# This directory is an overlay for a separate ht_infer checkout. Dynamic
# loading keeps this source tree IDE-clean without shipping fake framework
# modules that could shadow the real package after deployment.
_AlgorithmBase = getattr(import_module("ht_infer.algorithms.base"), "Algorithm")
register_algorithm = getattr(
    import_module("ht_infer.core.registry"), "register_algorithm"
)


_ALGORITHM_NAME = "multi_model_registration"
_IMAGE_TYPES = {"AUTO", "RGB", "SAR", "GRAY"}
_PROCESS_METADATA = "ht_infer_process.json"
_BUNDLED_PROJECT_ROOT = Path(__file__).resolve().parent / "backend_project"


def _path(value: Any, field_name: str) -> Path:
    if value is None or not str(value).strip():
        raise ValueError(f"Missing required configuration field: {field_name}")
    return Path(str(value)).expanduser().resolve()


def _existing_file(value: Any, field_name: str) -> Path:
    path = _path(value, field_name)
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} does not exist or is not a file: {path}")
    return path


def _existing_directory(value: Any, field_name: str) -> Path:
    path = _path(value, field_name)
    if not path.is_dir():
        raise NotADirectoryError(f"{field_name} does not exist or is not a directory: {path}")
    return path


def _optional_file(value: Any, field_name: str) -> Optional[Path]:
    if value is None or not str(value).strip():
        return None
    return _existing_file(value, field_name)


def _image_type(value: Any, field_name: str) -> str:
    image_type = str(value or "AUTO").upper()
    if image_type not in _IMAGE_TYPES:
        choices = ", ".join(sorted(_IMAGE_TYPES))
        raise ValueError(f"{field_name} must be one of {choices}; got {value!r}")
    return image_type


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _copy_file(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(source), str(destination))
    return destination


def _latest(paths: Iterable[Path]) -> Optional[Path]:
    existing = [path for path in paths if path.is_file()]
    return max(existing, key=lambda path: path.stat().st_mtime) if existing else None


class MultiModelRegistrationAlgorithm(_AlgorithmBase):
    """Run the existing registration CLI as one black-box infer operation."""

    name = _ALGORITHM_NAME

    @staticmethod
    def _inputs(context: _JobContextProtocol) -> Dict[str, Any]:
        input_cfg = context.section("input")
        return {
            "img_a": _existing_file(input_cfg.get("img_a"), "input.img_a"),
            "img_b": _existing_file(input_cfg.get("img_b"), "input.img_b"),
            "img_a_type": _image_type(input_cfg.get("img_a_type"), "input.img_a_type"),
            "img_b_type": _image_type(input_cfg.get("img_b_type"), "input.img_b_type"),
            "shp": _optional_file(input_cfg.get("shp"), "input.shp"),
        }

    @staticmethod
    def _project(context: _JobContextProtocol) -> Dict[str, Path]:
        algorithm_cfg = context.section("algorithm")
        configured_root = (
            algorithm_cfg.get("project_root")
            or os.environ.get("MULTI_MODEL_REGISTRATION_ROOT")
            or _BUNDLED_PROJECT_ROOT
        )
        project_root = _existing_directory(
            configured_root, "algorithm.project_root"
        )
        entrypoint = project_root / str(algorithm_cfg.get("entrypoint") or "main.py")
        entrypoint = entrypoint.resolve()
        try:
            entrypoint.relative_to(project_root)
        except ValueError as exc:
            raise ValueError("algorithm.entrypoint must stay inside algorithm.project_root") from exc
        if not entrypoint.is_file():
            raise FileNotFoundError(f"Registration entrypoint does not exist: {entrypoint}")
        return {"project_root": project_root, "entrypoint": entrypoint}

    @staticmethod
    def _registration_dir(context: _JobContextProtocol) -> Path:
        infer_dir = getattr(context.artifacts, "infer_dir", None)
        if infer_dir is None:
            masks_dir = getattr(context.artifacts, "masks_dir", None)
            if masks_dir is None:
                raise AttributeError(
                    "ht_infer ArtifactPaths must expose infer_dir or masks_dir"
                )
            infer_dir = Path(masks_dir).parent
        path = Path(infer_dir) / "registration"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def preprocess(
        self, context: _JobContextProtocol, metrics: _StageMetricsProtocol
    ) -> None:
        inputs = self._inputs(context)
        project = self._project(context)

        manifest = {
            "job_type": "image_registration",
            "item_count": 1,
            # ht_infer consumers that require the historic tile contract can
            # treat this as one task. No image tiling occurs in this adapter.
            "tile_count": 1,
            "tiles": [{"id": "registration_job"}],
            "items": [
                {
                    "id": "registration_job",
                    "img_a": str(inputs["img_a"]),
                    "img_b": str(inputs["img_b"]),
                    "img_a_type": inputs["img_a_type"],
                    "img_b_type": inputs["img_b_type"],
                    "shp": str(inputs["shp"]) if inputs["shp"] else None,
                }
            ],
        }
        manifest_path = Path(context.artifacts.manifest)
        _write_json(manifest_path, manifest)

        metrics.values.update(
            {
                "job_type": manifest["job_type"],
                "item_count": 1,
                "tile_count": 1,
                "manifest": str(manifest_path),
                "img_a": str(inputs["img_a"]),
                "img_b": str(inputs["img_b"]),
                "shp": str(inputs["shp"]) if inputs["shp"] else None,
                "project_root": str(project["project_root"]),
                "entrypoint": str(project["entrypoint"]),
            }
        )

    def _command(
        self, context: _JobContextProtocol, output_dir: Path
    ) -> List[str]:
        inputs = self._inputs(context)
        project = self._project(context)
        algorithm_cfg = context.section("algorithm")
        infer_cfg = context.section("infer")
        post_cfg = context.section("postprocess")

        python_executable = str(
            algorithm_cfg.get("python_executable") or sys.executable
        )
        command = [
            python_executable,
            str(project["entrypoint"]),
            "--img-a-path",
            str(inputs["img_a"]),
            "--img-a-type",
            inputs["img_a_type"],
            "--img-b-path",
            str(inputs["img_b"]),
            "--img-b-type",
            inputs["img_b_type"],
            "--output-dir",
            str(output_dir),
        ]

        value_options = (
            ("matcher_profile", "--matcher-profile"),
            ("model_weight", "--model-weight"),
            ("tile_size", "--tile-size"),
            ("batch_size", "--batch-size"),
        )
        for key, option in value_options:
            value = infer_cfg.get(key)
            if value is not None and str(value).strip():
                command.extend([option, str(value)])

        if inputs["shp"] is not None:
            command.extend(["--shp-path", str(inputs["shp"])])
        if bool(infer_cfg.get("enable_coarse", False)):
            command.append("--enable-coarse")
        if bool(infer_cfg.get("only_generate_matches", False)):
            command.append("--only-generate-matches")
        if bool(post_cfg.get("save_only_one", False)):
            command.append("--save-only-one")
        return command

    def infer(
        self, context: _JobContextProtocol, metrics: _StageMetricsProtocol
    ) -> None:
        project = self._project(context)
        infer_cfg = context.section("infer")
        output_dir = self._registration_dir(context)
        command = self._command(context, output_dir)

        environment = os.environ.copy()
        cuda_id = infer_cfg.get("cuda_id", infer_cfg.get("device", "auto"))
        if cuda_id is not None and str(cuda_id).lower() != "auto":
            environment["CUDA_VISIBLE_DEVICES"] = str(cuda_id)

        process_log = output_dir / "ht_infer_subprocess.log"
        started = time.time()
        launch_error = None
        completed = None
        try:
            with process_log.open("w", encoding="utf-8", errors="replace") as stream:
                completed = subprocess.run(
                    command,
                    cwd=str(project["project_root"]),
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        except OSError as exc:
            launch_error = exc
        elapsed = time.time() - started

        process_metadata = {
            "command": command,
            "cwd": str(project["project_root"]),
            "cuda_visible_devices": environment.get("CUDA_VISIBLE_DEVICES"),
            "return_code": completed.returncode if completed is not None else None,
            "wall_seconds": round(elapsed, 6),
            "log": str(process_log),
            "launch_error": str(launch_error) if launch_error else None,
        }
        metadata_path = output_dir / _PROCESS_METADATA
        _write_json(metadata_path, process_metadata)
        metrics.values.update(process_metadata)
        metrics.values["process_metadata"] = str(metadata_path)
        metrics.values["registration_dir"] = str(output_dir)

        if launch_error is not None:
            raise launch_error
        if completed.returncode != 0:
            raise subprocess.CalledProcessError(completed.returncode, command)

    def postprocess(
        self, context: _JobContextProtocol, metrics: _StageMetricsProtocol
    ) -> None:
        inputs = self._inputs(context)
        infer_cfg = context.section("infer")
        post_cfg = context.section("postprocess")
        registration_dir = self._registration_dir(context)
        post_dir = Path(context.artifacts.post_dir)
        post_dir.mkdir(parents=True, exist_ok=True)

        matches = registration_dir / "matches_global.npz"
        result_tif = registration_dir / f"output_{inputs['img_b'].name}"
        aligned_shp = (
            registration_dir / f"aligned_{inputs['shp'].name}"
            if inputs["shp"] is not None
            else None
        )
        only_matches = bool(infer_cfg.get("only_generate_matches", False))

        if not matches.is_file():
            raise FileNotFoundError(f"Missing registration matches: {matches}")
        if not only_matches and not result_tif.is_file():
            raise FileNotFoundError(f"Missing registered raster: {result_tif}")
        if aligned_shp is not None and not only_matches and not aligned_shp.is_file():
            raise FileNotFoundError(f"Missing aligned vector output: {aligned_shp}")

        published_matches = None
        if bool(post_cfg.get("publish_matches", True)):
            published_matches = _copy_file(matches, post_dir / matches.name)

        published_tif = None
        if result_tif.is_file() and bool(post_cfg.get("publish_result_tif", True)):
            published_tif = _copy_file(result_tif, post_dir / "registered.tif")

        published_vector = None
        vector_file_count = 0
        if aligned_shp is not None and aligned_shp.is_file():
            vector_dir = post_dir / "aligned_vector"
            vector_dir.mkdir(parents=True, exist_ok=True)
            for sidecar in aligned_shp.parent.glob(f"{aligned_shp.stem}.*"):
                if sidecar.is_file():
                    _copy_file(sidecar, vector_dir / sidecar.name)
                    vector_file_count += 1
            published_vector = vector_dir / aligned_shp.name

        published_visualization = None
        visualization = _latest(registration_dir.glob("vis_check_*.jpg"))
        if visualization is not None and bool(
            post_cfg.get("publish_visualization", True)
        ):
            published_visualization = _copy_file(
                visualization, post_dir / "visualization" / visualization.name
            )

        config_snapshot = registration_dir / "config_snapshot.py"
        published_config = None
        if config_snapshot.is_file():
            published_config = _copy_file(config_snapshot, post_dir / config_snapshot.name)

        run_log = _latest(registration_dir.glob("run_log_*.txt"))
        published_log = None
        if run_log is not None:
            published_log = _copy_file(run_log, post_dir / "run_log.txt")

        process_metadata_path = registration_dir / _PROCESS_METADATA
        process_return_code = None
        if process_metadata_path.is_file():
            process_metadata = json.loads(process_metadata_path.read_text(encoding="utf-8"))
            process_return_code = process_metadata.get("return_code")

        metrics.values.update(
            {
                "registration_dir": str(registration_dir),
                "result_tif": str(published_tif) if published_tif else None,
                "matches_file": str(published_matches) if published_matches else None,
                "aligned_shp": str(published_vector) if published_vector else None,
                "visualization": (
                    str(published_visualization) if published_visualization else None
                ),
                "config_snapshot": str(published_config) if published_config else None,
                "run_log": str(published_log) if published_log else None,
                "result_tif_exists": result_tif.is_file(),
                "matches_exists": matches.is_file(),
                "aligned_shp_exists": aligned_shp.is_file() if aligned_shp else None,
                "vector_file_count": vector_file_count,
                "only_generate_matches": only_matches,
                "process_return_code": process_return_code,
            }
        )


register_algorithm(_ALGORITHM_NAME, MultiModelRegistrationAlgorithm)
