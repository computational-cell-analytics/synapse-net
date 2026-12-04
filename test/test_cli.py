import os
import platform
import sys
import unittest

from subprocess import run
from shutil import rmtree

import imageio.v3 as imageio
import mrcfile
from synapse_net.sample_data import get_sample_data


class TestParseVoxelSize(unittest.TestCase):
    def test_parse_voxel_size(self):
        from synapse_net.tools.cli import _parse_voxel_size

        self.assertIsNone(_parse_voxel_size(None))
        self.assertEqual(_parse_voxel_size([5.0]), {"z": 5.0, "y": 5.0, "x": 5.0})
        self.assertEqual(_parse_voxel_size([25.0, 5.0, 5.0]), {"z": 25.0, "y": 5.0, "x": 5.0})
        with self.assertRaises(ValueError):
            _parse_voxel_size([5.0, 5.0])


@unittest.skipIf(platform.system() == "Windows", "CLI does not work on Windows")
class TestCLI(unittest.TestCase):
    tmp_dir = "tmp"

    def setUp(self):
        self.data_path = get_sample_data("tem_2d")
        os.makedirs(self.tmp_dir, exist_ok=True)

    def tearDown(self):
        try:
            rmtree(self.tmp_dir)
        except OSError:
            pass

    def check_segmentation_result(self):
        output_path = os.path.join(self.tmp_dir, "tem_2d_prediction.tif")
        self.assertTrue(os.path.exists(output_path))

        prediction = imageio.imread(output_path)
        with mrcfile.open(self.data_path, "r") as f:
            data = f.data[:]
        self.assertEqual(prediction.shape, data.shape)

        num_labels = prediction.max()
        self.assertGreater(num_labels, 1)

        # import napari
        # v = napari.Viewer()
        # v.add_image(data)
        # v.add_labels(prediction)
        # napari.run()

    def test_segmentation_cli(self):
        if platform.system() == "Windows":
            cmd = [
                sys.executable, "-m",  "synapse_net.run_segmentation",
                "-i", self.data_path, "-o", self.tmp_dir, "-m", "vesicles_2d"
            ]
        else:
            cmd = ["synapse_net.run_segmentation", "-i", self.data_path, "-o", self.tmp_dir, "-m", "vesicles_2d"]
        run(cmd)
        self.check_segmentation_result()

    def test_segmentation_cli_with_scale(self):
        if platform.system() == "Windows":
            cmd = [
                sys.executable, "-m", "synapse_net.run_segmentation",
                "-i", self.data_path, "-o", self.tmp_dir, "-m", "vesicles_2d",
                "--scale", "0.5"
            ]
        else:
            cmd = [
                "synapse_net.run_segmentation", "-i", self.data_path, "-o", self.tmp_dir, "-m", "vesicles_2d",
                "--scale", "0.5"
            ]
        run(cmd)
        self.check_segmentation_result()

    def test_segmentation_cli_with_checkpoint(self):
        from synapse_net.inference.inference import get_model_path

        model_path = get_model_path("vesicles_2d")
        cmd = [
            "synapse_net.run_segmentation", "-i", self.data_path, "-o", self.tmp_dir, "-m", "vesicles_2d",
            "-c", model_path,
        ]
        run(cmd)
        self.check_segmentation_result()


if __name__ == "__main__":
    unittest.main()
