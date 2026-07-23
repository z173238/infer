import os
import sys
import time

from multi_model_registration.pipeline.cli_config import create_config_snapshot, parse_args
from multi_model_registration.pipeline.logging import DualLogger


if __name__ == "__main__":
    args = parse_args()
    time_suffix = time.strftime("%Y%m%d_%H%M%S", time.localtime())

    if args.output_dir is None:
        import config as base_config
        args.output_dir = base_config.OUTPUT_DIR

    os.makedirs(args.output_dir, exist_ok=True)
    log_file_path = os.path.join(args.output_dir, f"run_log_{time_suffix}.txt")
    sys.stdout = DualLogger(log_file_path, sys.stdout)
    sys.stderr = DualLogger(log_file_path, sys.stderr)

    print("==================================================")
    print(f" 新任务启动 | 日志同步保存至 {log_file_path}")
    print("==================================================")

    config_module = create_config_snapshot(args)
    print(f"[Config] 配置快照已加载 ({os.path.join(args.output_dir, 'config_snapshot.py')})，原config.py未被修改。")

    from multi_model_registration.pipeline.runner import run_pipeline

    run_pipeline(config_module, setup_logging=False)
