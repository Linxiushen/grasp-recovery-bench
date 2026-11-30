"""Run actual 96px RGB trajectories against the seeded privileged teacher."""
from time import perf_counter
from importlib.metadata import version
import json
import platform

import numpy as np

from .simulator import PickPlaceSim


def run():
    cases = []
    with PickPlaceSim() as sim:
        original = sim.reset(2)
        sim.step(np.zeros(4))
        repeated = sim.reset(2)
        assert all(np.array_equal(original[k], repeated[k]) for k in original)
        assert repeated["rgb"].shape == (96, 96, 3)
        assert repeated["rgb"].dtype == np.uint8
        assert repeated["proprio"].shape == (4,)
        started = perf_counter()
        for seed in range(6):
            for kind in ("clean", "missed_grasp", "dropped_object"):
                obs = sim.reset(seed)
                trigger = success = first_grasp = None
                height_at_trigger = min_after = None
                miss_confirmed = False
                lost_grasp = regained = False
                for _ in range(sim.horizon):
                    t = sim.telemetry()
                    xyz, hand = t["object_xyz"], obs["proprio"][:3]
                    if trigger is None:
                        miss_ready = np.linalg.norm(hand[:2] - xyz[:2]) < 0.025 and hand[2] < 0.09 and xyz[2] < 0.035
                        drop_ready = t["grasp_success"] and xyz[2] >= 0.055
                        if ((kind == "missed_grasp" and miss_ready) or
                            (kind == "dropped_object" and drop_ready)):
                            sim.inject(kind)
                            trigger = t["step"]
                            height_at_trigger = min_after = float(xyz[2])
                    obs, _, done, _ = sim.step(sim.expert_action())
                    t = sim.telemetry()
                    if first_grasp is None and t["grasp_success"]:
                        first_grasp = t["step"]
                    if trigger is not None:
                        if kind == "dropped_object" and not t["grasp_success"]:
                            lost_grasp = True
                        if lost_grasp and t["grasp_success"]:
                            regained = True
                        min_after = min(min_after, float(t["object_xyz"][2]))
                        if kind == "missed_grasp" and t["step"] == trigger + 8:
                            miss_confirmed = (float(obs["proprio"][3]) < 0.8 and
                                np.linalg.norm(obs["proprio"][:2] - t["object_xyz"][:2]) > 0.04)
                    if t["success"]:
                        success = t["step"]
                        break
                    if done:
                        break
                fall = None if trigger is None else round(height_at_trigger - min_after, 3)
                cases.append(dict(seed=seed, condition=kind, trigger=trigger,
                                  grasp=first_grasp, success=success, steps=t["step"],
                                  fall_m=fall, miss_confirmed=bool(miss_confirmed),
                                  contact_lost=lost_grasp, contact_regained=regained))
        elapsed = perf_counter() - started
    for case in cases:
        assert case["success"] is not None, case
        if case["condition"] == "missed_grasp":
            assert case["miss_confirmed"], case
        if case["condition"] == "dropped_object":
            assert case["fall_m"] > 0.025 and case["contact_lost"] and case["contact_regained"], case
    return dict(platform=platform.platform(), python=platform.python_version(),
                versions={p:version(p) for p in ("metaworld","mujoco","gymnasium","numpy")},
                rgb_steps_per_s=round(sum(c["steps"] for c in cases)/elapsed,1),
                deterministic_rgb_reset=True, cases=cases)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
