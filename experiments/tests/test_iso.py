# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

import unittest

from experiments.studies import iso


class IsoTest(unittest.TestCase):
    def test_interpolates_between_swept_sizes(self):
        curve = {8: 0.49, 16: 0.66, 20: 0.92, 24: 1.03, 32: 1.15, 64: 2.18}
        self.assertAlmostEqual(iso.equal_time_n(curve, 0.79), 18.0)
        self.assertAlmostEqual(iso.equal_time_n(curve, 0.66), 16.0)
        self.assertAlmostEqual(iso.equal_time_n(curve, 1.665), 48.0)

    def test_outside_the_sweep_is_refused(self):
        with self.assertRaises(ValueError):
            iso.equal_time_n({8: 0.49, 16: 0.66}, 0.3)

    def test_allowed_sizes_and_batches(self):
        """Up to 16 candidates run as one batch; up to 32 as two equal batches; beyond that in batches of 16."""
        self.assertEqual([iso.nearest_allowed(x) for x in (5.4, 16.2, 18.6, 19.7, 23.1, 40.0, 57.0)],
                         [(5, 5), (16, 16), (18, 9), (20, 10), (24, 12), (48, 16), (64, 16)])

    def test_tolerance(self):
        self.assertTrue(iso.within(0.92, 0.90))
        self.assertFalse(iso.within(1.03, 0.90))


if __name__ == "__main__":
    unittest.main()
