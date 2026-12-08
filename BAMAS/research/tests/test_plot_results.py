"""Guard paired-question comparisons and the cost/reward interpretation."""

import unittest

import pandas as pd

from BAMAS.research.plot_results import average_difficulty_by_called_model, common_frames, correlation, cost_accuracy_tradeoffs, metrics, pareto_frontier, validate_frame


class PlotDataTests(unittest.TestCase):
    def frame(self, ids=(1, 2, 3)):
        rows = []
        for qid in ids:
            cost = (20 * .05 + 100 * .4) / 1e6
            correct = int(qid % 2 == 1)
            rows.append({"question_id": qid, "selected_arm": 0,
                         "difficulty_weak": .4, "difficulty_intermediate": .3,
                         "difficulty_strong": .1, "input_tokens": 20,
                         "output_tokens": 100, "correctness": correct, "cost": cost,
                         "latency": qid, "budget": .001, "cost_weight": .2,
                         "reward": correct - .2 * cost / .001})
        return pd.DataFrame(rows)

    def test_comparisons_use_sorted_intersection_of_question_ids(self):
        frames = {"a": validate_frame(self.frame((3, 1, 2)), "a"),
                  "b": validate_frame(self.frame((2, 3, 4)), "b")}
        matched, ids = common_frames(frames)
        self.assertEqual(ids, [2, 3])
        for frame in matched.values():
            self.assertEqual(frame.question_id.tolist(), [2, 3])
            self.assertEqual(metrics(frame)["accuracy"], .5)

    def test_metrics_sum_cost_and_both_token_directions(self):
        frame = validate_frame(self.frame(), "fixture")
        result = metrics(frame)
        self.assertEqual(result["questions"], 3)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["mean_total_tokens"], 120)
        self.assertAlmostEqual(result["total_cost_usd"], 3 * .000041)

    def test_invalid_cost_cannot_be_silently_plotted(self):
        frame = self.frame()
        frame.loc[0, "cost"] = 100
        with self.assertRaisesRegex(ValueError, "recorded costs"):
            validate_frame(frame, "fixture")

    def test_invalid_reward_cannot_be_silently_plotted(self):
        frame = self.frame()
        frame.loc[0, "reward"] = 100
        with self.assertRaisesRegex(ValueError, "reward is inconsistent"):
            validate_frame(frame, "fixture")

    def test_duplicate_question_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_frame(self.frame((1, 1)), "fixture")

    def test_never_selected_model_has_undefined_correlation(self):
        value = correlation(pd.Series([.2, .4, .6]), pd.Series([0., 0., 0.]))
        self.assertTrue(pd.isna(value))

    def test_pareto_frontier_requires_a_strict_improvement(self):
        points = {"cheap": {"mean_cost_usd": 1, "accuracy": .6},
                  "balanced": {"mean_cost_usd": 2, "accuracy": .8},
                  "dominated": {"mean_cost_usd": 3, "accuracy": .7},
                  "tie": {"mean_cost_usd": 2, "accuracy": .8},
                  "strong": {"mean_cost_usd": 4, "accuracy": .9}}
        self.assertEqual(pareto_frontier(points), ["cheap", "balanced", "tie", "strong"])

    def test_cost_savings_and_accuracy_change_have_consistent_signs(self):
        baseline = validate_frame(self.frame(), "baseline")
        router = baseline.copy()
        router["cost"] = baseline.cost / 2
        router["correctness"] = 1
        frames = {name: baseline for name in ("weak", "intermediate", "strong")}
        frames.update({name: router for name in ("linucb_earlier", "linucb_warm_start")})
        table = cost_accuracy_tradeoffs(frames)
        self.assertEqual(len(table), 6)
        self.assertTrue((table.cost_savings_percent == 50).all())
        self.assertTrue((table.accuracy_change_pp > 0).all())

    def test_pool_means_are_conditioned_on_the_called_model(self):
        frame = self.frame()
        frame["selected_arm"] = [0, 0, 2]
        frame["difficulty_weak"] = [.2, .4, .9]
        frame["difficulty_intermediate"] = [.1, .3, .8]
        frame["difficulty_strong"] = [.05, .15, .7]
        table = average_difficulty_by_called_model(frame).set_index("selected_arm")
        self.assertEqual(table.loc[0, "calls"], 2)
        self.assertAlmostEqual(table.loc[0, "mean_difficulty_weak"], .3)
        self.assertAlmostEqual(table.loc[0, "mean_difficulty_intermediate"], .2)
        self.assertAlmostEqual(table.loc[0, "mean_difficulty_strong"], .1)
        self.assertEqual(table.loc[2, "calls"], 1)
        self.assertAlmostEqual(table.loc[2, "mean_difficulty_weak"], .9)
        self.assertEqual(table.loc[1, "calls"], 0)
        self.assertTrue(pd.isna(table.loc[1, "mean_difficulty_weak"]))


if __name__ == "__main__":
    unittest.main()
