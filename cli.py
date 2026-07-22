from __future__ import annotations

import argparse
from ht_infer.runners.pipeline import run_local, run_stage

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ht-infer", description="Run ht_apply inference pipeline stages.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command in ("preprocess", "infer", "postprocess"):
        stage_parser = subparsers.add_parser(command)
        stage_parser.add_argument("-c", "--config", required=True, help="Path to job YAML/JSON config.")

        stage_parser.add_argument(
            "--no-require-marker",
            action="store_true",
            help="Skip status marker checks for this stage.",
        )

    local_parser = subparsers.add_parser("run-local")
    local_parser.add_argument("-c", "--config", required=True, help="Path to job YAML/JSON config.")
    legacy_dw19c = subparsers.add_parser(
        "dw19c-legacy",
        help="Run dw_seg_19c with the legacy shell-script arguments.",
    )
    legacy_dw19c.add_argument("--tifName", required=True, help="TIF file name under /workspace/TIF by default.")
    legacy_dw19c.add_argument("--outputTag", required=True, help="Output tag used for result and workspace dirs.")
    legacy_dw19c.add_argument("--taskInstanceId", required=True, help="Task instance id.")
    legacy_dw19c.add_argument("--callbackMode", required=True, help="Callback variable name in api_config.py.")
    legacy_dw19c.add_argument("--classId", default="", help="Optional comma-separated class ids to keep.")
    legacy_dw19c.add_argument("--cudaId", default="0", help="CUDA id forwarded to cztools mmseg inference.")
    legacy_dw19c.add_argument("--pathTif", default="", help="Optional absolute TIF path for local debugging.")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "run-local":
        run_local(args.config)
    else:
        run_stage(args.config, args.command, require_markers=not args.no_require_marker)


if __name__ == "__main__":
    main()
