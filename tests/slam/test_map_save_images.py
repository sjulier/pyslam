"""
* This file is part of PYSLAM
*
* Copyright (C) 2016-present Luigi Freda <luigi dot freda at gmail dot com>
*
* PYSLAM is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* PYSLAM is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with PYSLAM. If not, see <http://www.gnu.org/licenses/>.
*
* Parameters.kMapSaveImages: with False, save_system_state writes the frames and keyframes without
* their images, the map file is much smaller, and the saved map still loads with every keyframe
* and point. Uses the core PYSLAM_USE_CPP selects.
"""

import json
import os
import tempfile
import unittest

from slam_test_support import make_slam, track_sequence

from pyslam.config_parameters import Parameters
from pyslam.slam import Frame

FRAME_IDS = list(range(0, 12))
IMAGE_FIELDS = ("img", "depth_img", "img_right", "semantic_img", "semantic_instances_img", "mask")


class TestMapSaveImages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._saved = (Parameters.kMapSaveImages, Parameters.kLocalMappingSimulateBusyTimeInSingleThread)
        Parameters.kLocalMappingSimulateBusyTimeInSingleThread = False
        cls.tmp = tempfile.TemporaryDirectory()
        cls.slam = make_slam(cls._Case())
        track_sequence(cls.slam, FRAME_IDS)
        cls.num_keyframes = cls.slam.map.num_keyframes()
        cls.num_points = cls.slam.map.num_points()
        cls.paths = {}
        for save_images in (True, False):
            Parameters.kMapSaveImages = save_images
            path = os.path.join(cls.tmp.name, f"state_{save_images}")
            cls.slam.save_system_state(path)
            cls.paths[save_images] = path

    @classmethod
    def tearDownClass(cls):
        Parameters.kMapSaveImages, Parameters.kLocalMappingSimulateBusyTimeInSingleThread = cls._saved
        Frame.is_serialize_imgs = True
        for fn in reversed(cls._Case.cleanups):
            fn()
        cls.tmp.cleanup()

    class _Case:  # make_slam registers its cleanup on a test case
        cleanups = []

        def addCleanup(self, fn):
            self.cleanups.append(fn)

    def _keyframes(self, save_images):
        with open(os.path.join(self.paths[save_images], "map.json")) as f:
            map_json = json.load(f)["map"]
        if isinstance(map_json, str):  # the C++ core writes the map as a JSON string
            map_json = json.loads(map_json)
        return map_json["keyframes"]

    def test_images_saved_by_default(self):
        kfs = self._keyframes(True)
        self.assertGreater(len(kfs), 1)
        self.assertTrue(all(kf["img"] is not None and kf["depth_img"] is not None for kf in kfs))

    def test_no_images_when_off(self):
        kfs = self._keyframes(False)
        self.assertEqual(len(kfs), len(self._keyframes(True)))
        for kf in kfs:
            for field in IMAGE_FIELDS:
                self.assertIsNone(kf.get(field), f"keyframe {kf['id']} {field}")

    def test_file_much_smaller(self):
        size = {s: os.path.getsize(os.path.join(self.paths[s], "map.json")) for s in (True, False)}
        self.assertLess(size[False], size[True] / 3, size)

    def test_reload_without_images(self):
        slam = make_slam(self)
        slam.load_system_state(self.paths[False])
        self.assertEqual(slam.map.num_keyframes(), self.num_keyframes)
        self.assertEqual(slam.map.num_points(), self.num_points)
        # no image: None (Python core) or an empty array (C++ core)
        self.assertTrue(all(kf.img is None or kf.img.size == 0 for kf in slam.map.get_keyframes()))


if __name__ == "__main__":
    unittest.main()
