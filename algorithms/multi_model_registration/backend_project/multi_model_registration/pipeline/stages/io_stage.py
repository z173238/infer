import os

from osgeo import gdal

from multi_model_registration.io.data_io import read_geotiff_standardized


def load_pipeline_inputs(
    low_memory_mode, img_a_path, img_b_path, type_a, type_b, io_workers,
    runtime_config=None,
):
    if low_memory_mode:
        print(f"\n[IO] Running in DISK Mode. Skipping full image load.")
        full_img_a = img_a_path
        full_img_b = img_b_path

        if not os.path.exists(full_img_a) or not os.path.exists(full_img_b):
            raise RuntimeError("Input files not found.")

        # Read original dimensions for visualization scale calculation.
        ds_a = gdal.Open(img_a_path)
        raw_w_a, raw_h_a = ds_a.RasterXSize, ds_a.RasterYSize
        ds_b = gdal.Open(img_b_path)
        raw_w_b, raw_h_b = ds_b.RasterXSize, ds_b.RasterYSize
        ds_a = None
        ds_b = None
        return full_img_a, full_img_b, raw_w_a, raw_h_a, raw_w_b, raw_h_b

    print(f"\n[IO] Pre-loading Full Images to RAM (Workers: {int(io_workers)})...")
    # Use the standardized GeoTIFF reader for full-resolution RAM input.
    full_img_a = read_geotiff_standardized(
        img_a_path, type_a, num_threads=int(io_workers), runtime_config=runtime_config
    )
    full_img_b = read_geotiff_standardized(
        img_b_path, type_b, num_threads=int(io_workers), runtime_config=runtime_config
    )

    if full_img_a is None or full_img_b is None:
        raise RuntimeError("Failed to load images into memory.")
    print(f"[IO] Images Loaded. A:{full_img_a.shape}, B:{full_img_b.shape}")

    # Preserve original dimensions for downstream visualization.
    raw_h_a, raw_w_a = full_img_a.shape
    raw_h_b, raw_w_b = full_img_b.shape
    return full_img_a, full_img_b, raw_w_a, raw_h_a, raw_w_b, raw_h_b
