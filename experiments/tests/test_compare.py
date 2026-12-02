# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

import unittest

from experiments.studies import compare


def episodes(distances_cm):
    return {("Toaster", 10 + i, 0): {"final_distance_m": d / 100, "success": d <= 5.0} for i, d in enumerate(distances_cm)}


class CompareTest(unittest.TestCase):
    def test_verdict_follows_the_handoff_rule(self):
        """Keeps: at most one seed in ten fewer reached and the paired interval includes zero or is closer. Loses:
        three in ten fewer, or an interval wholly on the further side. Otherwise undecided."""
        ref = episodes([2.0, 3.0, 4.0, 2.5, 3.5, 12.0, 15.0, 3.0, 2.0, 4.0])  # 8 of 10 reached
        same = compare.paired(ref, episodes([2.2, 2.8, 4.1, 2.4, 3.6, 11.0, 16.0, 3.1, 1.9, 4.2]))
        self.assertEqual((same["verdict"], same["reached_fewer"], same["n"]), ("keeps", 0, 10))
        further = compare.paired(ref, episodes([8.0, 9.0, 9.5, 8.5, 9.0, 18.0, 21.0, 9.0, 8.0, 10.0]))
        self.assertEqual(further["verdict"], "loses")
        self.assertGreater(further["lo"], 0)
        # two fewer reached with a wide interval around zero: neither rule applies
        mixed = compare.paired(ref, episodes([2.0, 3.0, 6.0, 2.5, 6.5, 6.0, 9.0, 3.0, 2.0, 4.0]))
        self.assertEqual((mixed["reached_fewer"], mixed["verdict"]), (2, "undecided"))
        closer = compare.paired(ref, episodes([1.0, 2.0, 3.0, 1.5, 2.5, 4.0, 4.5, 2.0, 1.0, 3.0]))
        self.assertEqual(closer["verdict"], "keeps")
        self.assertLess(closer["hi"], 0)

    def test_pairs_only_common_episodes(self):
        ref = episodes([2.0, 3.0, 4.0, 5.0])
        arm = episodes([2.0, 3.0, 4.0])
        self.assertEqual(compare.paired(ref, arm)["n"], 3)


if __name__ == "__main__":
    unittest.main()
