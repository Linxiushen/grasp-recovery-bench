"""Test a frozen visual policy against a camera-image registration shift."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sim_recovery.episodes import parse_seeds, run_episode
from sim_recovery.evaluation import summarize_paired
from sim_recovery.simulator import PickPlaceSim
from sim_recovery.vision_controller import VisionController


class ShiftedImagePolicy:
    def __init__(self, policy: VisionController, pixels: int):
        self.policy = policy
        self.pixels = pixels

    def reset(self) -> None:
        self.policy.reset()

    def act(self, rgb, proprio):
        shifted = rgb.copy()
        if self.pixels > 0:
            shifted[:, :self.pixels] = 0
            shifted[:, self.pixels:] = rgb[:, :-self.pixels]
        elif self.pixels < 0:
            shifted[:, self.pixels:] = 0
            shifted[:, :self.pixels] = rgb[:, -self.pixels:]
        return self.policy.act(shifted, proprio)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seeds", default="11000:11020")
    parser.add_argument("--shift-x", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < abs(args.shift_x) < 96:
        parser.error("--shift-x must be nonzero and smaller than the image width")
    seeds = parse_seeds(args.seeds)
    conditions = ["clean", "missed_grasp", "dropped_object"]
    nominal = VisionController.load(args.model)
    shifted = ShiftedImagePolicy(VisionController.load(args.model), args.shift_x)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with PickPlaceSim() as sim:
        with (args.out / "episodes.jsonl").open("w") as file:
            for seed in seeds:
                for condition in conditions:
                    for name, policy in (("vision_nominal", nominal),
                                         (f"vision_shift_x{args.shift_x}", shifted)):
                        episode = run_episode(sim, seed=seed, condition=condition,
                                              policy=policy, policy_name=name, capture=False)
                        row = episode.row(split="robustness")
                        rows.append(row)
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                        file.flush()
    report = summarize_paired(
        rows, baseline="vision_nominal", candidate=f"vision_shift_x{args.shift_x}",
        split="robustness", expected_seeds=seeds, expected_conditions=conditions,
        development_seeds=range(0, 123),
    )
    config = {
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shift_x_pixels": args.shift_x, "seeds": seeds, "conditions": conditions,
        "policy_input_transform": "horizontal image translation, zero fill",
        "simulator_input": "unchanged",
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit(f"incomplete robustness benchmark: {report['diagnostics']}")
    for condition, group in report["conditions"].items():
        print(condition, {policy: metrics["success"]["count"]
                          for policy, metrics in group["policies"].items()})


if __name__ == "__main__":
    main()
