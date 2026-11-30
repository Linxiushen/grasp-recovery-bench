"""Paired, episode-level scoring for held-out simulated grasp recovery.

Freeze policies, horizon, seeds and the scenario grid before collecting test
episodes. Use disjoint training/validation/test seeds. The runner owns fault
timing and placement; use its exact condition labels to keep each distribution
separate. Supply expected_seeds and expected_conditions to detect cases absent
for *both* policies. Never pass this score-only evidence to a policy.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from math import ceil, floor, sqrt, log, log1p, exp, expm1, comb
from numbers import Integral
from operator import itemgetter
from random import Random
from statistics import median
from typing import Any


def _rate(count: int, total: int) -> dict:
    """Wilson score interval for a binomial rate; null when undefined."""
    if total == 0:
        return {"count": count, "total": 0, "rate": None, "ci95": None}
    p = count / total
    z = 1.959963984540054
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    half = z * sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / scale
    return {"count": count, "total": total, "rate": p,
            "ci95": [0.0 if count == 0 else center - half,
                     1.0 if count == total else center + half]}


def _validate(record: Mapping, clean_condition: str) -> str | None:
    steps = record.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
        return "steps must be a positive integer"
    if not isinstance(record.get("success"), bool):
        return "success must be a boolean"
    event, success, regrasp = (record.get(key) for key in
                               ("event_step", "success_step", "regrasp_step"))
    intervention = record.get("intervention_step")
    for name, value, low, high in (("intervention_step", intervention, 0, steps - 1),
                                   ("event_step", event, 0, steps),
                                   ("success_step", success, 1, steps),
                                   ("regrasp_step", regrasp, 1, steps)):
        if value is not None and (isinstance(value, bool) or
                not isinstance(value, Integral) or not low <= value <= high):
            return f"{name} must be null or an integer in [{low}, {high}]"
    if (success is not None) != record["success"]:
        return "success and success_step disagree"
    if event is not None and record["condition"] == clean_condition:
        return "a clean episode has an event"
    if intervention is not None and record["condition"] == clean_condition:
        return "a clean episode has a commanded fault"
    if intervention is not None and event is not None and intervention > event:
        return "the observed fault precedes the intervention"
    if "intervention_step" in record and intervention is None and event is not None:
        return "observed assigned fault has no intervention"
    if regrasp is not None and (event is None or regrasp <= event):
        return "regrasp requires a preceding event"
    if event is not None and success is not None and success <= event:
        return "success must follow event"
    if success is not None and regrasp is not None and regrasp > success:
        return "regrasp follows terminal success"
    return None


def _verified_regrasp_then_goal(row: Mapping) -> bool:
    # Validation enforces event_step < regrasp_step <= success_step.
    return row["success"] and row.get("event_step") is not None and row.get("regrasp_step") is not None


def _episode_metrics(rows: list[Mapping], perturbed: bool) -> dict:
    goal_success = _rate(sum(r["success"] for r in rows), len(rows))
    out = {"success": goal_success, "metaworld_goal_success": goal_success}
    if not perturbed:
        return out
    exposed = [r for r in rows if r.get("event_step") is not None]
    if all("intervention_step" in r for r in rows):
        commands = sum(r["intervention_step"] is not None for r in rows)
        observed_commands = sum(r.get("intervention_step") is not None for r in exposed)
        out["intervention_commanded"] = _rate(commands, len(rows))
        out["physical_fault_given_command"] = _rate(observed_commands, commands)
    recovered = [r for r in exposed if r["success"]]
    # The upstream goal is a proximity check. An object can enter it after a
    # fault without producing any new contact-and-lift observation.
    regrasp_then_goal = sum(_verified_regrasp_then_goal(r) for r in rows)
    times = [r["success_step"] - r["event_step"] for r in recovered]
    regrasp_times = [r["regrasp_step"] - r["event_step"] for r in exposed
                     if r.get("regrasp_step") is not None]
    out.update({
        "event_triggered": _rate(len(exposed), len(rows)),
        "post_event_success_given_event": _rate(len(recovered), len(exposed)),
        "post_event_success_all_assigned": _rate(len(recovered), len(rows)),
        "verified_regrasp_then_goal_given_event": _rate(regrasp_then_goal, len(exposed)),
        "verified_regrasp_then_goal_all_assigned": _rate(regrasp_then_goal, len(rows)),
        "steps_to_success_after_event_median": median(times) if times else None,
        "regrasp_given_event": _rate(len(regrasp_times), len(exposed)),
        "steps_to_regrasp_after_event_median": median(regrasp_times) if regrasp_times else None,
    })
    return out


def _bounded_delta_ci95(delta: float, n: int) -> list[float]:
    """Two-sided KL-Chernoff interval for the mean of independent paired differences.

    Transform {-1, 0, 1} to {0, 0.5, 1}. The Bernoulli Chernoff bound applies
    to observations anywhere in [0, 1] by convexity of the exponential. Invert
    each one-sided bound at 0.025 and transform endpoints back to [-1, 1].
    """
    cutoff = log(40) / n
    if delta == 1:
        return [2 * exp(-cutoff) - 1, 1.0]
    if delta == -1:
        return [-1.0, 2 * (-expm1(-cutoff)) - 1]
    mean = (1 + delta) / 2
    def root(low, high, lower_endpoint):
        for _ in range(55):
            mid = (low + high) / 2
            if mid == low or mid == high:
                break
            divergence = (mean * (log(mean) - log(mid)) +
                          (1 - mean) * (log1p(-mean) - log1p(-mid)))
            if (divergence > cutoff) == lower_endpoint:
                low = mid
            else:
                high = mid
        return low if lower_endpoint else high
    return [2 * root(0.0, mean, True) - 1, 2 * root(mean, 1.0, False) - 1]


def _paired_difference(pairs, draws, rng_seed, outcome=itemgetter("success")):
    changes = [int(outcome(right)) - int(outcome(left)) for left, right in pairs]
    n = len(changes)
    result = {"n_pairs": n, "wins": changes.count(1), "losses": changes.count(-1),
              "ties": changes.count(0), "delta": None, "delta_ci95": None,
              "sign_test_pvalue": None, "bootstrap_ci95": None}
    if n == 0:
        return result
    result["delta"] = sum(changes) / n
    result["delta_ci95"] = _bounded_delta_ci95(result["delta"], n)
    wins, losses = result["wins"], result["losses"]
    unequal = wins + losses
    # Under equal marginal success, wins conditional on discordance are
    # Binomial(unequal, 1/2). All ties supply no evidence against the null.
    tail_count = sum(comb(unequal, k) for k in range(min(wins, losses) + 1))
    result["sign_test_pvalue"] = min(1.0, (2 * tail_count) / (1 << unequal))
    if min(changes) == max(changes):
        result["bootstrap_ci95_reason"] = "All observed differences are identical."
        return result
    rng = Random(rng_seed)
    samples = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(draws))
    def quantile(q):
        index = (draws - 1) * q
        left, right = floor(index), ceil(index)
        return samples[left] + (index - left) * (samples[right] - samples[left])
    result["bootstrap_ci95"] = [quantile(0.025), quantile(0.975)]
    return result


def summarize_paired(
    rows: Iterable[Mapping], *, baseline: str, candidate: str,
    clean_condition: str = "clean", split: str = "test",
    expected_seeds: Iterable[int] | None = None,
    expected_conditions: Iterable[str] | None = None,
    development_seeds: Iterable[int] = (),
    bootstrap_draws: int = 2000, bootstrap_seed: int = 83191,
) -> dict[str, Any]:
    """Compare the same policies on the same seeds within each condition.

    Required fields per record: policy, condition, seed, success, steps,
    success_step (on success). event_step marks a physically applied fault, or
    null for an untriggered scheduled fault. Split defaults to 'test' for rows
    without a split. Provide one case per seed per condition; for a second
    variant use a distinct condition. Supply all training and tuning seeds as
    development_seeds to flag test reuse. All rates and deltas are fractions.

    All summaries use complete valid pairs only. The report flags missing,
    malformed and duplicated cases, and sets complete=False if any are found.
    Other policies and other data splits are intentionally excluded.
    """
    if not baseline or not candidate or baseline == candidate:
        raise ValueError("baseline and candidate must be distinct nonempty labels")
    if bootstrap_draws < 2:
        raise ValueError("bootstrap_draws must be at least two")
    grid: dict[tuple[str, int, str], list[tuple[int, Mapping]]] = defaultdict(list)
    observed_seeds: set[int] = set()
    observed_conditions: set[str] = set()
    diagnostics = []
    ignored = 0
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            diagnostics.append({"row": index, "issue": "record is not a mapping"})
            continue
        if row.get("split", "test") != split or row.get("policy") not in (baseline, candidate):
            ignored += 1
            continue
        seed, condition = row.get("seed"), row.get("condition")
        if not isinstance(seed, Integral) or isinstance(seed, bool) or not isinstance(condition, str) or not condition:
            diagnostics.append({"row": index, "issue": "invalid seed or condition"})
            continue
        observed_seeds.add(seed)
        observed_conditions.add(condition)
        grid[condition, seed, row["policy"]].append((index, row))

    seeds = set(expected_seeds) if expected_seeds is not None else observed_seeds
    conditions = set(expected_conditions) if expected_conditions is not None else observed_conditions
    for condition, seed, policy in sorted(grid):
        if seed not in seeds or condition not in conditions:
            diagnostics.append({"condition": condition, "seed": seed, "policy": policy,
                                "issue": "outside expected grid"})
    if not conditions or not seeds:
        diagnostics.append({"issue": "empty evaluation grid"})
    for seed in sorted(seeds & set(development_seeds)):
        diagnostics.append({"seed": seed, "issue": "evaluation seed used during development"})

    paired: dict[str, dict[int, tuple[Mapping, Mapping]]] = {}
    by_condition = {}
    evidence = []
    for condition in sorted(conditions):
        matched = {}
        for seed in sorted(seeds):
            records = []
            for policy in (baseline, candidate):
                entries = grid.get((condition, seed, policy), [])
                issue = {0: "missing record", 1: None}.get(len(entries), "duplicate records")
                if issue is None:
                    issue = _validate(entries[0][1], clean_condition)
                if issue:
                    diagnostics.append({"condition": condition, "seed": seed, "policy": policy,
                                        "rows": [index for index, _ in entries], "issue": issue})
                else:
                    records.append(entries[0][1])
            if len(records) == 2:
                matched[seed] = tuple(records)
                for row in records:
                    evidence.append({key: row.get(key) for key in (
                        "seed", "condition", "policy", "steps", "success", "intervention_step", "event_step",
                        "success_step", "regrasp_step", "event_facts")})
        paired[condition] = matched
        pairs = list(matched.values())
        group = {
            "planned_pairs": len(seeds),
            "paired_success_difference": _paired_difference(pairs, bootstrap_draws, bootstrap_seed),
            "policies": {p: _episode_metrics([pair[k] for pair in pairs], condition != clean_condition)
                         for k, p in enumerate((baseline, candidate))},
        }
        if condition != clean_condition:
            group["paired_verified_regrasp_then_goal_difference"] = _paired_difference(
                pairs, bootstrap_draws, bootstrap_seed, outcome=_verified_regrasp_then_goal)
            both_exposed = [(left, right) for left, right in pairs
                            if left.get("event_step") is not None
                            and right.get("event_step") is not None]
            group["success_difference_both_exposed"] = _paired_difference(
                both_exposed, bootstrap_draws, bootstrap_seed)
        by_condition[condition] = group

    # Changing the task for both policies and changing just the policy are
    # different contrasts. Match seed IDs again for the former.
    clean = paired.get(clean_condition, {})
    for condition, matched in paired.items():
        if condition == clean_condition:
            continue
        common = sorted(clean.keys() & matched.keys())
        by_condition[condition]["condition_minus_clean"] = {
            p: _paired_difference([(clean[s][k], matched[s][k]) for s in common],
                                   bootstrap_draws, bootstrap_seed)
            for k, p in enumerate((baseline, candidate))
        }

    return {
        "baseline": baseline, "candidate": candidate, "split": split,
        "complete": not diagnostics, "diagnostics": diagnostics, "ignored_rows": ignored,
        "conditions": by_condition, "episodes": evidence,
        "uncertainty": {
            "rate": "95% Wilson score interval",
            "paired_delta": "95% conservative KL-Chernoff interval for the mean "
                            "paired success difference, in delta_ci95",
            "paired_sign_test": "two-sided exact binomial test on discordant pairs, "
                                "unadjusted per condition",
            "bootstrap": "supplementary paired-seed percentile interval, "
                         "null for constant observed differences",
            "bootstrap_draws": bootstrap_draws, "bootstrap_seed": bootstrap_seed,
            "scope": "simulation seed variation only; fixed training run and perturbation schedule",
            "caveat": "Inference assumes independently sampled scenario seeds from "
                      "the intended population. Read small or selected panels descriptively.",
        },
    }
