import json
import unittest

from sim_recovery.evaluation import summarize_paired


def row(policy, seed, condition, won, event_step=None, **extra):
    return dict(policy=policy, seed=seed, condition=condition, steps=100,
                event_step=event_step, success=won, success_step=74 if won else None,
                **extra)


class PairedEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.grid = {"expected_seeds": [1, 2, 3], "expected_conditions": ["clean", "drop"],
                     "baseline": "a", "candidate": "b", "bootstrap_draws": 100}
        self.rows = [row(name, seed, condition, won, event)
                     for name, condition, results in [
                         ("a", "clean", [(True, None)] * 3),
                         ("b", "clean", [(True, None), (False, None), (True, None)]),
                         ("a", "drop", [(False, 35), (False, None), (True, 20)]),
                         ("b", "drop", [(True, 30), (True, None), (False, 15)])]
                     for seed, (won, event) in enumerate(results, 1)]

    def test_exposure_selection_and_clean_regression(self):
        summary = summarize_paired(self.rows, **self.grid)
        self.assertTrue(summary["complete"])
        self.assertEqual(summary["conditions"]["clean"]["paired_success_difference"]["delta"], -1/3)
        fault = summary["conditions"]["drop"]
        self.assertEqual(fault["paired_success_difference"]["delta"], 1/3)
        self.assertEqual(fault["success_difference_both_exposed"]["delta"], 0)
        self.assertEqual(fault["condition_minus_clean"]["a"]["delta"], -2/3)
        metric = fault["policies"]["b"]
        self.assertEqual(metric["success"]["rate"], 2/3)
        self.assertEqual(metric["post_event_success_all_assigned"]["rate"], 1/3)
        self.assertEqual(metric["post_event_success_given_event"]["rate"], 1/2)
        self.assertEqual(metric["steps_to_success_after_event_median"], 44)
        self.assertEqual(summary, summarize_paired(reversed(self.rows), **self.grid))
        self.assertEqual(len(summary["episodes"]), 12)
        json.dumps(summary, allow_nan=False)

    def test_missing_and_duplicate_pairs_are_flagged(self):
        rows = [r for r in self.rows if r["seed"] != 1]
        rows.append(rows[0])
        rows[-2]["success_step"] = -1
        result = summarize_paired(rows, **self.grid)
        self.assertFalse(result["complete"])
        issues = [x["issue"] for x in result["diagnostics"]]
        self.assertEqual(issues.count("missing record"), 4)
        self.assertIn("duplicate records", issues)
        self.assertTrue(any(issue.startswith("success_step must be") for issue in issues))
        self.assertEqual(result["conditions"]["clean"]["paired_success_difference"]["n_pairs"], 1)
        self.assertEqual(result["conditions"]["drop"]["paired_success_difference"]["n_pairs"], 1)

    def test_empty_and_unexposed_are_undefined(self):
        rows = [row(policy, 5, "drop", False) for policy in ["a", "b"]]
        result = summarize_paired(rows, baseline="a", candidate="b")
        group = result["conditions"]["drop"]
        self.assertIsNone(group["success_difference_both_exposed"]["delta"])
        self.assertIsNone(group["policies"]["a"]["post_event_success_given_event"]["rate"])
        self.assertEqual(group["policies"]["a"]["post_event_success_all_assigned"]["total"], 1)
        self.assertFalse(summarize_paired([], baseline="a", candidate="b")["complete"])

    def test_development_seed_reuse_and_other_policies(self):
        rows = self.rows + [row("oracle", 999, "pilot", True)]
        result = summarize_paired(rows, **self.grid, development_seeds=[2, 4])
        self.assertEqual(result["ignored_rows"], 1)
        self.assertEqual(result["diagnostics"], [
            {"seed": 2, "issue": "evaluation seed used during development"}])

    def test_release_command_does_not_count_as_a_physical_drop(self):
        rows = [row("a", 3, "drop", True, None, intervention_step=23),
                row("b", 3, "drop", True, 30, intervention_step=23, regrasp_step=48)]
        result = summarize_paired(rows, baseline="a", candidate="b")
        self.assertTrue(result["complete"])
        group = result["conditions"]["drop"]
        self.assertEqual(group["success_difference_both_exposed"]["n_pairs"], 0)
        self.assertEqual(group["policies"]["a"]["physical_fault_given_command"]["rate"], 0)
        self.assertEqual(group["policies"]["b"]["physical_fault_given_command"]["rate"], 1)
        self.assertEqual(result["episodes"][0]["intervention_step"], 23)

    def test_all_wins_losses_ties_convey_uncertainty_about_new_seeds(self):
        expected = 2 * 0.025 ** (1 / 6) - 1
        for a, b, delta, p in [(False, True, 1, 0.03125),
                               (True, False, -1, 0.03125),
                               (True, True, 0, 1.0)]:
            with self.subTest(delta=delta):
                rows = [row(policy, seed, "clean", outcome)
                        for seed in range(6) for policy, outcome in [("a", a), ("b", b)]]
                stat = summarize_paired(rows, baseline="a", candidate="b")[
                        "conditions"]["clean"]["paired_success_difference"]
                self.assertEqual(stat["sign_test_pvalue"], p)
                self.assertIsNone(stat["bootstrap_ci95"])
                self.assertTrue(stat["bootstrap_ci95_reason"])
                low, high = stat["delta_ci95"]
                self.assertLess(low, high)
                if delta == 0:
                    self.assertLess(low, 0)
                    self.assertAlmostEqual(-low, high)
                elif delta == 1:
                    self.assertAlmostEqual(low, expected)
                    self.assertEqual(high, 1)
                else:
                    self.assertEqual(low, -1)
                    self.assertAlmostEqual(high, -expected)

    def test_sign_test_excludes_ties_but_delta_uses_every_pair(self):
        results = [(False, True)] * 7 + [(True, False), (True, True), (False, False)]
        rows = [row(policy, seed, "clean", outcome)
                for seed, (a, b) in enumerate(results)
                for policy, outcome in [("a", a), ("b", b)]]
        stat = summarize_paired(rows, baseline="a", candidate="b")[
                "conditions"]["clean"]["paired_success_difference"]
        self.assertEqual(stat["delta"], .6)
        self.assertEqual(stat["sign_test_pvalue"], 18/256)
        self.assertLess(stat["delta_ci95"][0], stat["delta"])
        self.assertGreater(stat["delta_ci95"][1], stat["delta"])

    def test_joint_reacquisition_and_goal_with_different_denominators(self):
        episodes = [
            (True, None, None),   # goal attained before a fault was observed
            (True, 20, None),     # reached the target without a verified grasp
            (False, 20, 40),      # grasped again but never reached the target
            (True, 20, 74),       # verified lift and goal on the same observation
        ]
        rows = [row(policy, seed, "missed_grasp", success, event, regrasp_step=regrasp)
                for seed, (success, event, regrasp) in enumerate(episodes)
                for policy in ("a", "b")]
        group = summarize_paired(rows, baseline="a", candidate="b")["conditions"]["missed_grasp"]
        metrics = group["policies"]["a"]
        self.assertEqual(metrics["metaworld_goal_success"]["rate"], 3/4)
        self.assertEqual(metrics["post_event_success_given_event"]["rate"], 2/3)
        self.assertEqual(metrics["regrasp_given_event"]["rate"], 2/3)
        self.assertEqual(metrics["verified_regrasp_then_goal_given_event"]["rate"], 1/3)
        self.assertEqual(metrics["verified_regrasp_then_goal_all_assigned"]["rate"], 1/4)

    def test_paired_regrasp_uses_all_assigned_seeds(self):
        # Both policies reach the goal on every seed, but the two outcomes differ.
        # On seed 0 the baseline never even experiences the assigned perturbation.
        rows = []
        for seed, (a, b) in enumerate([
                ((None, None), (20, 40)), ((20, None), (20, 40)),
                ((20, 40), (20, None)), ((None, None), (None, None))]):
            for policy, (event, regrasp) in (("a", a), ("b", b)):
                rows.append(row(policy, seed, "drop", True, event, regrasp_step=regrasp))
                rows.append(row(policy, seed, "clean", True))
        report = summarize_paired(rows, baseline="a", candidate="b")
        joint_key = "paired_verified_regrasp_then_goal_difference"
        self.assertNotIn(joint_key, report["conditions"]["clean"])
        condition = report["conditions"]["drop"]
        self.assertEqual(condition["paired_success_difference"]["delta"], 0)
        joint = condition[joint_key]
        self.assertEqual((joint["n_pairs"], joint["wins"], joint["losses"], joint["ties"]),
                         (4, 2, 1, 1))
        self.assertEqual(joint["delta"], .25)
        self.assertEqual(joint["sign_test_pvalue"], 1.0)
        self.assertLess(joint["delta_ci95"][0], joint["delta"])
        self.assertGreater(joint["delta_ci95"][1], joint["delta"])


if __name__ == "__main__":
    unittest.main()
