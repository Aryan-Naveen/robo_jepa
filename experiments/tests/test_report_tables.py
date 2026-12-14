# Copyright (c) 2026 RoboJEPA experiment contributors.
# Licensed under the LICENSE file in the root directory of this source tree.

"""The report's tables, rebuilt from the result files in report/data/ (experiments/studies/report_tables.py)."""

import unittest

from experiments.studies import report_tables as rt


class CallsTable(unittest.TestCase):
    def setUp(self):
        self.rows = {r["name"]: r for r in rt.calls_table()}

    def test_reference_row_has_no_delta(self):
        ref = self.rows["1B, fp16, FlashAttention"]
        self.assertEqual(round(ref["ms"]), 284)
        self.assertIsNone(ref["time_pct"])
        self.assertIsNone(ref["error_pct"])

    def test_w8a8_rows_are_relative_to_the_fp16_reference(self):
        plain = self.rows["1B, W8A8 + SageAttention, no transform"]
        self.assertEqual(round(plain["ms"]), 226)
        self.assertAlmostEqual(plain["time_pct"], -20.5, places=1)
        self.assertAlmostEqual(plain["error_pct"], 1.81, places=2)
        chosen = self.rows["1B, W8A8 + SageAttention, Hadamard, offline + online"]
        self.assertEqual(round(chosen["ms"]), 237)
        self.assertAlmostEqual(chosen["time_pct"], -16.6, places=1)
        self.assertAlmostEqual(chosen["error_pct"], 0.39, places=2)

    def test_all_five_recipes_are_listed_in_the_reports_order(self):
        names = [r["name"] for r in rt.calls_table() if "W8A8" in r["name"]]
        self.assertEqual([n.split("SageAttention, ")[1] for n in names],
                         ["no transform", "diagonal, offline", "diagonal, offline + online", "Hadamard, offline",
                          "Hadamard, offline + online"])

    def test_rope_rows_compare_with_the_same_model_without_the_fast_path(self):
        big, small = self.rows["1B, fp16, RoPE fast path"], self.rows["22M, fp16, RoPE fast path"]
        self.assertAlmostEqual(big["ms"], 261.3, places=1)
        self.assertAlmostEqual(big["time_pct"], -7.9, places=1)
        self.assertAlmostEqual(small["ms"], 12.06, places=2)
        self.assertAlmostEqual(small["time_pct"], -28.7, places=1)
        self.assertEqual(big["error_pct"], 0.0)  # bit-identical outputs


class PlannersTable(unittest.TestCase):
    def setUp(self):
        self.rows = {r["name"]: r for r in rt.planners_table()}

    def test_baseline_and_combined_planner(self):
        base = self.rows["1B alone"]
        both = self.rows["Distilled 22M + W8A8 1B, RoPE fast path"]
        self.assertAlmostEqual(base["s_per_decision"], 4.66, places=2)
        self.assertEqual((base["reached"], base["episodes"]), (112, 150))
        self.assertAlmostEqual(both["s_per_decision"], 1.23, places=2)
        self.assertEqual((both["reached"], both["episodes"]), (111, 150))

    def test_a_distilled_drafter_carries_the_released_drafters_time(self):
        # distillation changes only the weights, so the drafter is not timed again
        alone, released = self.rows["Distilled 22M alone"], self.rows["Released 22M alone"]
        self.assertEqual(alone["s_per_decision"], released["s_per_decision"])
        self.assertAlmostEqual(alone["s_per_decision"], 0.31, places=2)
        self.assertEqual(alone["note"], rt.NOT_RETIMED)
        self.assertEqual(released["note"], "")
        self.assertEqual(alone["reached"], 114)

    def test_headline_speedup(self):
        h = rt.headline()
        self.assertAlmostEqual(h["speedup"], 3.8, places=1)
        self.assertEqual((h["baseline_reached"], h["combined_reached"], h["episodes"]), (112, 111, 150))


class LongHorizonTable(unittest.TestCase):
    def test_single_runs_and_the_pooled_distilled_runs(self):
        rows = {r["name"]: r for r in rt.long_horizon_table()}
        self.assertEqual((rows["1B alone"]["reached_pct"], rows["1B alone"]["runs"]), (52.0, 1))
        self.assertEqual(rows["Released 22M alone"]["reached_pct"], 38.0)
        self.assertEqual(rows["Released 22M + 1B"]["reached_pct"], 27.5)
        d = rows["Distilled 22M alone (1B teacher)"]
        self.assertEqual(d["runs"], 6)
        self.assertAlmostEqual(d["reached_pct"], 64.8, places=1)
        self.assertEqual((d["min_pct"], d["max_pct"]), (58.5, 69.5))
        self.assertEqual(rows["Fine-tuned 22M alone (no teacher)"]["runs"], 2)


class LongHorizonFirst60(unittest.TestCase):
    """The long-horizon column of the report's drafting table: the first 60 episodes, where every planner ran."""

    def setUp(self):
        self.rows = {r["name"]: r for r in rt.long_horizon_60_table()}

    def test_reached_counts(self):
        names = ["1B alone", "Released 22M alone", "Released 22M + 1B", "Distilled 22M alone", "Distilled 22M + 1B"]
        self.assertEqual(list(self.rows), names)
        self.assertEqual([self.rows[n]["reached"] for n in names], [33, 22, 19, 36, 29])
        self.assertEqual({self.rows[n]["episodes"] for n in names}, {60})

    def test_times_are_the_rtx_4090_episodes(self):
        self.assertAlmostEqual(self.rows["1B alone"]["s_per_decision"], 74.2, places=1)
        self.assertAlmostEqual(self.rows["Released 22M alone"]["s_per_decision"], 4.97, places=2)
        self.assertAlmostEqual(self.rows["Distilled 22M alone"]["s_per_decision"], 4.97, places=2)
        self.assertEqual(self.rows["Distilled 22M alone"]["note"], rt.NOT_RETIMED)

    def test_the_drafter_with_the_1b(self):
        released, distilled = self.rows["Released 22M + 1B"], self.rows["Distilled 22M + 1B"]
        self.assertAlmostEqual(released["s_per_decision"], 23.45, places=2)
        self.assertEqual(released["note"], "")
        self.assertEqual(distilled["s_per_decision"], released["s_per_decision"])
        self.assertEqual(distilled["note"], rt.NOT_RETIMED)


class HeldOutObstacle(unittest.TestCase):
    def test_drafters_distilled_without_the_test_obstacle(self):
        rows = {r["name"]: r for r in rt.held_out_table()}
        self.assertEqual(list(rows), ["Distilled 22M alone", "Distilled 22M + 1B"])
        alone, with_1b = rows["Distilled 22M alone"], rows["Distilled 22M + 1B"]
        self.assertEqual((alone["reached"], alone["episodes"]), (108, 150))
        self.assertEqual((with_1b["reached"], with_1b["episodes"]), (110, 150))
        self.assertAlmostEqual(alone["s_per_decision"], 0.31, places=2)
        self.assertAlmostEqual(with_1b["s_per_decision"], 1.50, places=2)
        self.assertEqual({alone["note"], with_1b["note"]}, {rt.NOT_RETIMED})


class LongHorizonTimes(unittest.TestCase):
    """The long-horizon episodes in planner_times_4090.json (one episode each, seed 0)."""

    def setUp(self):
        import json
        self.t = json.loads((rt.DATA / "planner_times_4090.json").read_text())["long_horizon"]

    def test_drafter_with_the_1b_calls_the_1b_on_a_quarter_of_the_candidates(self):
        alone, both = self.t["hard_1b_n0128"], self.t["hard_22m_1b_n0128"]
        self.assertEqual((alone["target_calls"], both["draft_calls"], both["target_calls"]), (2571, 2571, 651))
        self.assertAlmostEqual(both["total_s"] / 12, both["s_per_decision"], places=2)  # 12 decisions per episode

    def test_rope_fast_path_gives_the_same_episode(self):
        both, keys = self.t["hard_22m_1b_n0128"], self.t["hard_22m_1b_n0128_rope_keys"]
        self.assertTrue(keys["identical_to_reference"])
        self.assertEqual(keys["final_cm"], both["final_cm"])
        self.assertLess(keys["s_per_decision"], both["s_per_decision"])


class Render(unittest.TestCase):
    def test_markdown_holds_every_table_and_the_headline(self):
        text = rt.render()
        for needle in ("3.8x", "| 1B alone | 4.66 | 112 of 150 |", "Hadamard, offline + online", "64.8%",
                       "| Released 22M + 1B | 23.45 | 19 of 60 |  |", "| 1B alone | 74.20 | 33 of 60 |",
                       "| Distilled 22M alone | 0.31 | 108 of 150 |"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
