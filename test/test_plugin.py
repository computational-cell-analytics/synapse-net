import os
import unittest


# We just test that the plugins can be imported.
class TestPlugin(unittest.TestCase):
    def test_distance_measure_widget(self):
        from synapse_net.tools.distance_measure_widget import DistanceMeasureWidget

    def test_morphology_widget(self):
        from synapse_net.tools.morphology_widget import MorphologyWidget

    def test_segmentation_widget(self):
        from synapse_net.tools.segmentation_widget import SegmentationWidget

    def test_vesicle_pool_widget(self):
        from synapse_net.tools.vesicle_pool_widget import VesiclePoolWidget


class TestVolumeReader(unittest.TestCase):
    def test_read_ome_zarr_scale_level(self):
        import tempfile
        import numpy as np
        import zarr
        from synapse_net.tools.volume_reader import get_reader

        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "raw.zarr")
            f = zarr.open_group(root, mode="w", zarr_format=3)
            axes = [{"name": ax, "type": "space", "unit": "micrometer"} for ax in "zyx"]
            datasets = []
            for level, scale in enumerate(([0.025, 0.005, 0.005], [0.05, 0.04, 0.04])):
                f.create_array(f"s{level}", data=np.zeros((2, 4, 4), dtype="uint8"))
                datasets.append({"path": f"s{level}", "coordinateTransformations": [{"type": "scale", "scale": scale}]})
            f.attrs["multiscales"] = [{"axes": axes, "datasets": datasets}]

            for path, name, voxel_size in (
                (root, "raw", {"z": 25.0, "y": 5.0, "x": 5.0}),
                (os.path.join(root, "s1") + "/", "raw_s1", {"z": 50.0, "y": 40.0, "x": 40.0}),
            ):
                (data, attrs), = get_reader(path)(path)
                self.assertEqual(attrs["name"], name)
                self.assertEqual(attrs["metadata"]["voxel_size"], voxel_size)


if __name__ == "__main__":
    unittest.main()
