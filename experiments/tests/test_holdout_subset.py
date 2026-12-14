# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""`bench --holdout --n-clips N`: the clip order is a fixed permutation, so a smaller set is a prefix of a larger
cached one (same seed) and needs no second pass through the encoder."""
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch

from experiments import bench


class HoldoutSubsetTest(unittest.TestCase):
    def setUp(self):
        self.stub = types.ModuleType("eval_droid_holdout")  # the eval module is imported by name inside bench
        self.stub.ensure_metadata = lambda data: self.fail("the dataset must not be touched")
        self.previous = sys.modules.get("eval_droid_holdout")
        sys.modules["eval_droid_holdout"] = self.stub

    def tearDown(self):
        if self.previous is None:
            del sys.modules["eval_droid_holdout"]
        else:
            sys.modules["eval_droid_holdout"] = self.previous

    def test_prefix_of_a_larger_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "droid"
            data.mkdir()
            torch.save({"clips": list(range(8)), "n_episodes": 3}, Path(tmp) / "droid_holdout_clips_n8_s5.pt")
            torch.save({"clips": list(range(100, 116)), "n_episodes": 3}, Path(tmp) / "droid_holdout_clips_n16_s5.pt")
            torch.save({"clips": list(range(50, 58)), "n_episodes": 3}, Path(tmp) / "droid_holdout_clips_n8_s6.pt")
            loader = lambda: self.fail("the encoder must not be loaded")  # noqa: E731
            self.assertEqual(list(bench.holdout_clips(data, loader, 8, 5)), list(range(8)))   # the exact cache
            self.assertEqual(list(bench.holdout_clips(data, loader, 4, 5)), [0, 1, 2, 3])     # smallest larger one
            self.assertEqual(list(bench.holdout_clips(data, loader, 12, 5)), list(range(100, 112)))
            self.assertEqual(list(bench.holdout_clips(data, loader, 4, 6)), [50, 51, 52, 53])  # per seed


if __name__ == "__main__":
    unittest.main()
