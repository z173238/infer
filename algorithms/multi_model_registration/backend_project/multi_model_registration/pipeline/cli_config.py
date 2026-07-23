import argparse
import importlib.util
import os
import re
import uuid


def create_config_snapshot(args):
    """将命令行覆盖写入输出目录快照，并加载为独立任务配置。"""
    current_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    original_config_path = os.path.join(current_dir, "config.py")

    if args.output_dir is None:
        import config as base_config
        args.output_dir = base_config.OUTPUT_DIR

    os.makedirs(args.output_dir, exist_ok=True)
    snapshot_path = os.path.join(args.output_dir, "config_snapshot.py")

    with open(original_config_path, "r", encoding="utf-8") as f:
        content = f.read()

    updates = {
        "IMG_A_PATH": args.img_a_path,
        "TYPE_A": f"ImgType.{args.img_a_type.upper()}" if args.img_a_type else None,
        "IMG_B_PATH": args.img_b_path,
        "TYPE_B": f"ImgType.{args.img_b_type.upper()}" if args.img_b_type else None,
        "MATCHER_PROFILE": getattr(args, "matcher_profile", None),
        "MATCHER_CHECKPOINT_OVERRIDE": args.model_weight,
        "OUTPUT_DIR": args.output_dir,
        "ONLY_GENERATE_MATCHES": args.only_generate_matches,
        "ENABLE_COARSE_OFFSET": args.enable_coarse,
        "TILE_SIZE": getattr(args, "tile_size", None),
        "BATCH_SIZE": args.batch_size,
        "SAVE_ONLY_ONE": getattr(args, "save_only_one", False),
        "SHP_PATH": args.shp_path,
    }

    for key, value in updates.items():
        if value is None:
            continue
        if isinstance(value, bool):
            new_val = str(value)
        elif isinstance(value, str) and not str(value).startswith("ImgType."):
            # repr 会正确转义 Windows 路径中的反斜杠；直接拼双引号会把
            # ``\n``/``\t`` 误解释成换行和制表符，导致快照加载后的路径改变。
            new_val = repr(value)
        else:
            new_val = str(value)

        pattern = rf"(?m)^(\s*{re.escape(key)}\s*=\s*).+?(\s*(?:#.*)?)$"
        content = re.sub(pattern, lambda m: f"{m.group(1)}{new_val}{m.group(2) or ''}", content)

    with open(snapshot_path, "w", encoding="utf-8") as f:
        f.write(content)

    return load_config_snapshot(snapshot_path)


def load_config_snapshot(config_path):
    """加载独立配置模块；不覆盖 sys.modules['config']。"""
    module_name = f"_pipeline_runtime_config_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, config_path)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)
    return config_module


def parse_args():
    """解析任务级动态参数；未指定的选项继续继承根目录 config.py。"""
    from multi_model_registration.matching.profiles import available_matcher_profiles

    parser = argparse.ArgumentParser(description="多模态遥感影像配准脚本")
    parser.add_argument("--img-a-path", type=str, default=None, help="参考影像 A 的路径")
    parser.add_argument(
        "--img-a-type",
        type=str,
        choices=["AUTO", "RGB", "SAR", "GRAY", "auto", "rgb", "sar", "gray"],
        default=None,
        help="影像 A 类型；AUTO 会自动选择标准化策略",
    )
    parser.add_argument("--img-b-path", type=str, default=None, help="待配准影像 B 的路径")
    parser.add_argument(
        "--img-b-type",
        type=str,
        choices=["AUTO", "RGB", "SAR", "GRAY", "auto", "rgb", "sar", "gray"],
        default=None,
        help="影像 B 类型；AUTO 会自动选择标准化策略",
    )
    parser.add_argument("--shp-path", type=str, default=None, help="可选的联动配准 Shapefile 路径")
    parser.add_argument(
        "--only-generate-matches",
        default=None,
        action="store_true",
        help="只生成匹配点和可视化，跳过 Warp 与后评估",
    )
    parser.add_argument("--model-weight", type=str, default=None, help="临时覆盖当前 Profile 的模型权重路径")
    parser.add_argument(
        "--matcher-profile",
        type=str,
        choices=available_matcher_profiles(),
        default=None,
        help="选择模型插件 Profile，并同时切换其置信度与阈值语义",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="本次任务输出目录")
    parser.add_argument(
        "--enable-coarse",
        default=None,
        action="store_true",
        help="开启粗配准偏移修正",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=None,
        help="动态覆盖 TILE_SIZE，且必须满足当前 Profile 的输入倍数",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="动态覆盖 BATCH_SIZE；始终表示每张显卡的 batch size",
    )
    parser.add_argument(
        "--save-only-one",
        default=None,
        action="store_true",
        help="清理中间结果，只保留最终配准影像和必要产物",
    )
    return parser.parse_args()
