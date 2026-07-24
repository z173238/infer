"""Class metadata for the submitted unified checkpoint.

The numeric IDs are the original SM3Det head IDs and therefore must not be
renumbered in postprocessing. Infrared classes remain described for checkpoint
compatibility but are outside the current acceptance scope.
"""

CATEGORY_INFO = [
    {"id": 0, "name": "ship", "modality": "sar", "color": [0, 174, 239]},
    {"id": 1, "name": "aircraft", "modality": "sar", "color": [237, 28, 36]},
    {"id": 2, "name": "car", "modality": "sar", "color": [255, 127, 39]},
    {"id": 3, "name": "tank", "modality": "sar", "color": [163, 73, 164]},
    {"id": 4, "name": "bridge", "modality": "sar", "color": [34, 177, 76]},
    {"id": 5, "name": "harbor", "modality": "sar", "color": [0, 162, 232]},
    {
        "id": 6,
        "name": "small-vehicle",
        "modality": "optical",
        "color": [255, 201, 14],
    },
    {
        "id": 7,
        "name": "large-vehicle",
        "modality": "optical",
        "color": [255, 127, 39],
    },
    {"id": 8, "name": "plane", "modality": "optical", "color": [237, 28, 36]},
    {"id": 9, "name": "ship", "modality": "optical", "color": [0, 174, 239]},
    {"id": 10, "name": "harbor", "modality": "optical", "color": [0, 162, 232]},
    {
        "id": 11,
        "name": "tennis-court",
        "modality": "optical",
        "color": [181, 230, 29],
    },
    {
        "id": 12,
        "name": "soccer-ball-field",
        "modality": "optical",
        "color": [34, 177, 76],
    },
    {
        "id": 13,
        "name": "ground-track-field",
        "modality": "optical",
        "color": [0, 128, 0],
    },
    {
        "id": 14,
        "name": "baseball-diamond",
        "modality": "optical",
        "color": [185, 122, 87],
    },
    {
        "id": 15,
        "name": "swimming-pool",
        "modality": "optical",
        "color": [153, 217, 234],
    },
    {
        "id": 16,
        "name": "roundabout",
        "modality": "optical",
        "color": [255, 242, 0],
    },
    {
        "id": 17,
        "name": "basketball-court",
        "modality": "optical",
        "color": [255, 174, 201],
    },
    {
        "id": 18,
        "name": "storage-tank",
        "modality": "optical",
        "color": [163, 73, 164],
    },
    {
        "id": 19,
        "name": "bridge",
        "modality": "optical",
        "color": [112, 146, 190],
    },
    {
        "id": 20,
        "name": "helicopter",
        "modality": "optical",
        "color": [200, 191, 231],
    },
    {
        "id": 21,
        "name": "car",
        "modality": "infrared-out-of-scope",
        "color": [255, 128, 0],
    },
    {
        "id": 22,
        "name": "bus",
        "modality": "infrared-out-of-scope",
        "color": [128, 64, 0],
    },
    {
        "id": 23,
        "name": "freight-car",
        "modality": "infrared-out-of-scope",
        "color": [128, 0, 255],
    },
    {
        "id": 24,
        "name": "truck",
        "modality": "infrared-out-of-scope",
        "color": [64, 128, 128],
    },
    {
        "id": 25,
        "name": "van",
        "modality": "infrared-out-of-scope",
        "color": [192, 192, 192],
    },
]
