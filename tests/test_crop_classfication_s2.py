from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
CZTOOLS_ROOT = WORKSPACE_ROOT / "cztools"
if str(CZTOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(CZTOOLS_ROOT))

try:
    import numpy as np
    from cztools.infer.sentinel2_xgboost_runtime import build_feature_stack, predict_raster, resolve_feature_mode
except ImportError:
    np = None

try:
    import rasterio
    from rasterio.transform import from_origin
except ImportError:
    rasterio = None


class FakeModel:
    def __init__(self, feature_count: int) -> None:
        self.n_features_in_ = feature_count

    def predict_proba(self, values):
        scores = np.zeros((len(values), 3), dtype=np.float32)
        scores[:, 0] = 0.1
        scores[:, 1] = 0.2
        scores[:, 2] = 0.7
        return scores


class FeatureModeTest(unittest.TestCase):
    def test_auto_feature_mode_supports_both_legacy_models(self) -> None:
        if np is None:
            self.skipTest("numpy is required")
        self.assertEqual(
            resolve_feature_mode("auto", month_count=2, source_band_count=8, model_feature_count=16),
            "reflectance",
        )
        self.assertEqual(
            resolve_feature_mode("auto", month_count=2, source_band_count=8, model_feature_count=20),
            "reflectance_indices",
        )

@unittest.skipIf(np is None or rasterio is None, "numpy and rasterio are required")
class Sentinel2XgboostTest(unittest.TestCase):
    def _write_source(self, root: Path, month: int, value: float) -> Path:
        path = root / f"S2_{month}_demo.tif"
        data = np.full((8, 16, 16), value, dtype=np.float32)
        profile = {
            "driver": "GTiff",
            "height": 16,
            "width": 16,
            "count": 8,
            "dtype": "float32",
            "crs": "EPSG:4326",
            "transform": from_origin(100, 30, 0.001, 0.001),
        }
        with rasterio.open(path, "w", **profile) as destination:
            destination.write(data)
        return path

    def test_auto_feature_mode_supports_both_legacy_models(self) -> None:
        self.assertEqual(
            resolve_feature_mode("auto", month_count=2, source_band_count=8, model_feature_count=16),
            "reflectance",
        )
        self.assertEqual(
            resolve_feature_mode("auto", month_count=2, source_band_count=8, model_feature_count=20),
            "reflectance_indices",
        )

    def test_build_and_infer_both_feature_modes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_source(root, 202501, 100)
            self._write_source(root, 202502, 200)

            for expected_mode, feature_count in (("reflectance", 16), ("reflectance_indices", 20)):
                model = FakeModel(feature_count)
                feature_path = root / f"{expected_mode}.tif"
                metadata = build_feature_stack(
                    input_folder=root,
                    output_path=feature_path,
                    months=[202501, 202502],
                    model=model,
                    feature_mode="auto",
                )
                self.assertEqual(metadata["feature_mode"], expected_mode)
                with rasterio.open(feature_path) as source:
                    self.assertEqual(source.count, feature_count)

                mask_path = root / f"{expected_mode}_mask.tif"
                probability_path = root / f"{expected_mode}_prob.tif"
                stats = predict_raster(
                    model=model,
                    feature_tif=feature_path,
                    mask_tif=mask_path,
                    probability_tif=probability_path,
                    class_mapping={0: "other", 1: "rape", 2: "wheat"},
                )
                self.assertEqual(stats["pixel_count"], 256)
                with rasterio.open(mask_path) as source:
                    self.assertTrue(np.all(source.read(1) == 2))
                with rasterio.open(probability_path) as source:
                    self.assertEqual(source.count, 3)


if __name__ == "__main__":
    unittest.main()



