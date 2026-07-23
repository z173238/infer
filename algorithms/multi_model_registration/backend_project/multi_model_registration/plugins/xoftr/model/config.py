"""XoFTR 640 px 官方推理配置的轻量字典版本。"""

import copy


_DEFAULT_XOFTR_CONFIG = {
    "resolution": (8, 2),
    "fine_window_size": 5,
    "medium_window_size": 3,
    "resnet": {
        "initial_dim": 128,
        "block_dims": [128, 196, 256],
    },
    "coarse": {
        "inference": True,
        "d_model": 256,
        "d_ffn": 256,
        "nhead": 8,
        "layer_names": ["self", "cross"] * 4,
        "attention": "linear",
    },
    "match_coarse": {
        "inference": True,
        "d_model": 256,
        "thr": 0.3,
        "border_rm": 2,
        "match_type": "dual_softmax",
        "dsmax_temperature": 0.1,
        "train_coarse_percent": 0.2,
        "train_pad_num_gt_min": 200,
    },
    "fine": {
        "denser": False,
        "inference": True,
        "dsmax_temperature": 0.1,
        "thr": 0.1,
        "mlp_hidden_dim_coef": 2,
        "nhead_fine_level": 8,
        "nhead_medium_level": 7,
    },
}


def default_xoftr_config():
    """返回独立深拷贝，避免不同任务或 Profile 覆盖相互污染。"""
    return copy.deepcopy(_DEFAULT_XOFTR_CONFIG)
