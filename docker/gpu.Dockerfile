FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace/code/ht_apply

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    gdal-bin \
    libgdal-dev \
    libspatialindex-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY . /workspace/code/ht_apply

# Pin torch/mmcv/mmseg/mmdet to the versions used by the production model image.
# The commands below are placeholders for your internal CUDA/OpenMMLab stack.
RUN pip3 install -e . \
    && pip3 install pyyaml pillow numpy tqdm opencv-python-headless

CMD ["ht-infer", "--help"]
