FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /workspace/code/ht_apply

# Install system geospatial libraries according to your deployment base image.
# Example packages are intentionally kept explicit and conservative.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gdal-bin \
    libgdal-dev \
    libspatialindex-dev \
    && rm -rf /var/lib/apt/lists/*

COPY . /workspace/code/ht_apply

RUN pip install -e . \
    && pip install pyyaml geopandas rasterio shapely pyogrio pillow numpy tqdm opencv-python-headless

CMD ["ht-infer", "--help"]
