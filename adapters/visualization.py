from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def save_mask_visualizations(
    tiles_dir: str | Path,
    masks_dir: str | Path,
    output_dir: str | Path,
    category_info: List[Dict[str, Any]],
    max_show: int = 10,
) -> int:
    import numpy as np
    from PIL import Image
    from tqdm import tqdm
    from cztools import mask_tools as mt
    from cztools import utils

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # `cztools.show_masks` -> `cztools.image_tools.get_label_color` indexes the
    # palette via ``labels[index] - 1`` (assuming 1-based class ids map to
    # ``color_mask[id - 1]``). To stay correct for any algorithm configuration
    # we:
    #   1) drop the ``id == 0`` background/ignore class,
    #   2) build a sparse palette sized ``max(id)`` and scatter each colour at
    #      its real ``id - 1`` slot (default colour for unused slots),
    #   3) match boolean masks against each category's actual ``id``.
    # That makes the helper robust for sequential 1..N ids, dense 0/1
    # binary models, and sparse / non-contiguous ids like [2, 5, 10].
    BG_ID = 0
    DEFAULT_PALETTE_COLOR = (0, 0, 0)

    visible_categories = [c for c in category_info if int(c["id"]) != BG_ID]
    labels = [int(c["id"]) for c in visible_categories]

    if labels:
        palette_size = max(labels)
        color_masks: List[Any] = [DEFAULT_PALETTE_COLOR] * palette_size
        for cat in visible_categories:
            idx = int(cat["id"]) - 1
            if 0 <= idx < palette_size:
                color_masks[idx] = cat["color"]
    else:
        color_masks = [DEFAULT_PALETTE_COLOR]

    count = 0

    for image in tqdm(utils.list_image(str(masks_dir))[:max_show], desc="visualize masks"):
        base_name = image.split(".")[0]
        tile_path = Path(tiles_dir) / f"{base_name}.tif"
        mask_path = Path(masks_dir) / image
        if not tile_path.exists():
            continue
        ori_image = np.array(Image.open(tile_path))
        mask = np.array(Image.open(mask_path))
        masks = [mask == cid for cid in labels]
        vis = mt.show_masks(ori_image, masks, labels=labels, color_mask=color_masks)
        Image.fromarray(vis).save(output / f"{base_name}.png")
        count += 1
    return count
