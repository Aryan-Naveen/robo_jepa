# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

import random
import unittest

from experiments.studies import nstar


def curve(means, episodes=60, noise=1.0, seed=0):
    """{N: {episode: final cm}} with the given mean per N and a per-episode offset shared by every N (pairing)."""
    rng = random.Random(seed)
    offsets = {e: rng.gauss(0, 5) for e in range(episodes)}
    return {n: {e: m + offsets[e] + rng.gauss(0, noise) for e in offsets} for n, m in means.items()}


class NStarTest(unittest.TestCase):
    def test_knee_of_a_clean_curve(self):
        data = curve({8: 20, 16: 14, 32: 9, 64: 5, 128: 5, 256: 5})
        rule = nstar.pick(data)
        self.assertAlmostEqual(rule["plateau_cm"], 5.0, delta=0.5)
        self.assertEqual(rule["n_star"], 64)  # 32 is 4 cm above the plateau
        self.assertFalse(rule["rows"][32]["within_2cm"])
        self.assertTrue(rule["rows"][64]["qualifies"])

    def test_every_larger_n_must_qualify(self):
        """A lucky dip at a small N does not set N*: the sizes above it have to pass as well."""
        data = curve({16: 5, 32: 12, 64: 5, 128: 5, 256: 5})
        self.assertTrue(nstar.pick(data)["rows"][16]["qualifies"])
        self.assertEqual(nstar.pick(data)["n_star"], 64)

    def test_interval_against_the_largest_n(self):
        """Within 2 cm of the plateau is not enough when the paired difference to N = 256 is clearly positive."""
        data = curve({32: 6.8, 64: 5.6, 128: 5.0, 256: 5.0}, noise=0.2)
        rule = nstar.pick(data)
        self.assertTrue(rule["rows"][32]["within_2cm"])
        self.assertFalse(rule["rows"][32]["interval_includes_zero"])
        self.assertEqual(rule["n_star"], 128)  # 64 is also resolved from 256 at this noise level

    def test_only_sizes_divisible_by_four(self):
        data = curve({6: 5, 10: 5, 12: 5, 64: 5, 128: 5, 256: 5})
        self.assertEqual(nstar.pick(data)["n_star"], 12)

    def test_paired_on_common_episodes(self):
        data = curve({64: 5, 128: 5, 256: 5})
        del data[64][0]
        self.assertEqual(nstar.pick(data)["rows"][64]["pairs"], 59)


if __name__ == "__main__":
    unittest.main()
