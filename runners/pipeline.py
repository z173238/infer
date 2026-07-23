from __future__ import annotations

# Importing the algorithms package triggers module-level register_algorithm()
# side effects (see ht_infer/algorithms/building_detect/algorithm.py). Without
# this, the registry stays empty and create_algorithm() raises "Unknown algorithm".
import ht_infer.algorithms  # noqa: F401

from ht_infer.config.loader import load_config
from ht_infer.config.schema import validate_job_config
from ht_infer.core.context import JobContext
from ht_infer.core.metrics import MetricsWriter, measure_stage
from ht_infer.core.registry import create_algorithm
from ht_infer.io.shared_fs import (
    DONE,
    FAILED,
    READY_FOR_INFER,
    READY_FOR_POSTPROCESS,
    clear_status,
    require_status,
    write_status,
)


def load_context(config_path: str) -> JobContext:
    config = load_config(config_path)
    validate_job_config(config)
    context = JobContext.from_config(config)
    context.artifacts.ensure_base_dirs()
    return context


def run_stage(config_path: str, stage: str, require_markers: bool = True) -> None:
    context = load_context(config_path)
    algorithm = create_algorithm(context.algorithm_name)
    metrics_writer = MetricsWriter(context.artifacts.metrics_dir)

    try:
        if stage == "preprocess":
            clear_status(
                context.artifacts.status_dir,
                READY_FOR_INFER,
                READY_FOR_POSTPROCESS,
                DONE,
                FAILED,
            )
            with measure_stage(stage, context.job_id, context.algorithm_name) as metrics:
                algorithm.preprocess(context, metrics)
            metrics_writer.write_stage(metrics)
            write_status(context.artifacts.status_dir, READY_FOR_INFER, metrics.to_dict())
            return

        if stage == "infer":
            if require_markers:
                require_status(context.artifacts.status_dir, READY_FOR_INFER)
            clear_status(
                context.artifacts.status_dir,
                READY_FOR_POSTPROCESS,
                DONE,
                FAILED,
            )
            with measure_stage(stage, context.job_id, context.algorithm_name) as metrics:
                algorithm.infer(context, metrics)
            metrics_writer.write_stage(metrics)
            write_status(context.artifacts.status_dir, READY_FOR_POSTPROCESS, metrics.to_dict())
            return

        if stage == "postprocess":
            if require_markers:
                require_status(context.artifacts.status_dir, READY_FOR_POSTPROCESS)
            clear_status(context.artifacts.status_dir, DONE, FAILED)
            with measure_stage(stage, context.job_id, context.algorithm_name) as metrics:
                algorithm.postprocess(context, metrics)
            metrics_writer.write_stage(metrics)
            write_status(context.artifacts.status_dir, DONE, metrics.to_dict())
            return

        raise ValueError(f"Unknown stage: {stage}")
    except Exception as exc:
        write_status(context.artifacts.status_dir, FAILED, {"stage": stage, "error": repr(exc)})
        raise


def run_local(config_path: str) -> None:
    run_stage(config_path, "preprocess", require_markers=False)
    run_stage(config_path, "infer", require_markers=True)
    run_stage(config_path, "postprocess", require_markers=True)
