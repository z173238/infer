from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import ht_infer.algorithms  # noqa: F401
from ht_infer.core.registry import create_algorithm
from ht_infer.io.shared_fs import FAILED, clear_status, write_status


class IntegratedAlgorithmsTest(unittest.TestCase):
    def test_plugins_are_registered(self):
        self.assertEqual(
            create_algorithm("greenhouse_seg").name,
            "greenhouse_seg",
        )
        self.assertEqual(
            create_algorithm("windtank_detect").name,
            "windtank_detect",
        )
        self.assertEqual(
            create_algorithm("UniRS_detect").name,
            "UniRS_detect",
        )
        self.assertEqual(
            create_algorithm("drugcrop_detect").name,
            "drugcrop_detect",
        )
        self.assertEqual(
            create_algorithm("pinewilt_detect").name,
            "pinewilt_detect",
        )
        self.assertEqual(
            create_algorithm("solarpanel_detect").name,
            "solarpanel_detect",
        )

    def test_clear_status_removes_stale_failure(self):
        with TemporaryDirectory() as directory:
            status_dir = Path(directory)
            write_status(status_dir, FAILED, {"stage": "infer"})
            clear_status(status_dir, FAILED)
            self.assertFalse((status_dir / FAILED).exists())


if __name__ == "__main__":
    unittest.main()
