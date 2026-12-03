import os
import shutil
import tempfile
import unittest

import mrcfile
import numpy as np


@unittest.skipIf(shutil.which("imodauto") is None, "Requires IMOD")
class TestImod(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.mrc_path = os.path.join(self.tmp_dir, "tomo.mrc")
        with mrcfile.new(self.mrc_path, data=np.random.rand(16, 32, 40).astype("float32")) as f:
            f.voxel_size = 15.0
            f.header.origin = (150.0, 300.0, 750.0)

        self.segmentation = np.zeros((16, 32, 40), dtype="uint32")
        self.segmentation[4:9, 5:15, 10:30] = 1
        self.segmentation[10:14, 20:28, 5:12] = 2

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)

    def test_object_export_round_trip(self):
        from synapse_net.imod.export import export_segmentation, get_label_names
        from synapse_net.imod.to_imod import write_segmentation_to_imod

        mod_path = os.path.join(self.tmp_dir, "objects.mod")
        write_segmentation_to_imod(self.mrc_path, self.segmentation, mod_path)
        self.assertEqual(len(get_label_names(mod_path)), 1)

        mask = export_segmentation(mod_path, self.mrc_path)
        self.assertTrue(np.array_equal(np.where(mask), np.where(self.segmentation > 0)))


if __name__ == "__main__":
    unittest.main()
