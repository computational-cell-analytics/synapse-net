import unittest

import numpy as np
from elf.io import open_file
from synapse_net.sample_data import get_sample_data


class TestFileUtils(unittest.TestCase):

    def test_read_mrc_2d(self):
        from synapse_net.file_utils import read_mrc

        file_path = get_sample_data("tem_2d")
        data, voxel_size = read_mrc(file_path)

        with open_file(file_path, "r") as f:
            data_exp = f["data"][:]

        self.assertTrue(data.shape, data_exp.shape)
        self.assertTrue(np.allclose(data, data_exp))

        resolution = 0.592
        self.assertTrue(np.isclose(voxel_size["x"], resolution))
        self.assertTrue(np.isclose(voxel_size["y"], resolution))
        self.assertTrue(np.isclose(voxel_size["z"], 0.0))

    def test_read_mrc_3d(self):
        from synapse_net.file_utils import read_mrc

        file_path = get_sample_data("tem_tomo")
        data, voxel_size = read_mrc(file_path)

        with open_file(file_path, "r") as f:
            data_exp = f["data"][:]

        self.assertTrue(data.shape, data_exp.shape)
        self.assertTrue(np.allclose(data, data_exp))

        resolution = 1.554
        self.assertTrue(np.isclose(voxel_size["x"], resolution))
        self.assertTrue(np.isclose(voxel_size["y"], resolution))
        self.assertTrue(np.isclose(voxel_size["z"], resolution))

    def test_read_ome_zarr_units(self):
        import tempfile
        import zarr
        from synapse_net.file_utils import read_ome_zarr, read_voxel_size

        def write(path, unit, global_scale=None):
            f = zarr.open_group(path, mode="w", zarr_format=2)
            f.create_array("s0", data=np.zeros((2, 4, 4), dtype="uint8"))
            axes = [{"name": ax, "type": "space", **({"unit": unit} if unit else {})} for ax in "zyx"]
            multiscales = {"axes": axes, "datasets": [
                {"path": "s0", "coordinateTransformations": [{"type": "scale", "scale": [0.025, 0.005, 0.005]}]}
            ]}
            if global_scale:
                multiscales["coordinateTransformations"] = [{"type": "scale", "scale": global_scale}]
            f.attrs["multiscales"] = [multiscales]

        with tempfile.TemporaryDirectory() as tmp:
            path = f"{tmp}/um.ome.zarr"
            write(path, "micrometer")
            data, voxel_size = read_ome_zarr(path)
            self.assertEqual(data.shape, (2, 4, 4))
            self.assertEqual(voxel_size, {"z": 25.0, "y": 5.0, "x": 5.0})

            write(path, "nanometer", global_scale=[1000.0, 1000.0, 1000.0])
            self.assertEqual(read_voxel_size(path), {"z": 25.0, "y": 5.0, "x": 5.0})

            write(path, None)
            with self.assertWarns(UserWarning):
                self.assertIsNone(read_voxel_size(path))


if __name__ == "__main__":
    unittest.main()
