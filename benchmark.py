"""Run a frozen paired-seed simulated grasp-recovery benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from sim_recovery.episodes import CONDITIONS, parse_seeds, run_episode
from sim_recovery.evaluation import summarize_paired
from sim_recovery.policy import load_policy
from sim_recovery.simulator import PickPlaceSim
from sim_recovery.vision_controller import VisionController


SOURCE_FILES = (
    "simulator.py", "episodes.py", "benchmark.py", "evaluation.py",
    "policy.py", "train.py", "vision_controller.py", "train_perception.py",
)


def _participant(spec: str, label: str | None) -> tuple[str, Any, str, set[int]]:
    if spec in ("upstream_teacher", "recovery_teacher"):
        return label or spec, None, "upstream" if spec == "upstream_teacher" else "recovery", set()
    if Path(spec).suffix == ".npz":
        with np.load(spec, allow_pickle=False) as data:
            development = set(data["train_seeds"].astype(int).tolist())
        return label or "vision_controller", VisionController.load(spec), "recovery", development
    policy = load_policy(spec)
    mode = policy.metadata.get("mode", "model")
    development = set(policy.metadata.get("train_seeds", []))
    development.update(policy.metadata.get("validation_seeds", []))
    return label or f"bc_{mode}", policy, "recovery", development


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="model pickle or upstream_teacher")
    parser.add_argument("--candidate", required=True, help="model pickle or recovery_teacher")
    parser.add_argument("--baseline-label")
    parser.add_argument("--candidate-label")
    parser.add_argument("--seeds", default="10000:10030")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS,
                        default=list(CONDITIONS))
    parser.add_argument("--capture-seeds", default="", help="comma-separated seeds for video traces")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=200)
    parser.add_argument("--split", default="test")
    parser.add_argument("--development-seeds", default="",
                        help="all seeds viewed or tuned during development")
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        parser.error("--seeds must contain unique integers")
    if len(args.conditions) != len(set(args.conditions)) or "clean" not in args.conditions:
        parser.error("--conditions must be unique and include clean")
    captured = set(parse_seeds(args.capture_seeds)) if args.capture_seeds else set()
    if not captured <= set(seeds):
        parser.error("--capture-seeds must be a subset of --seeds")
    baseline = _participant(args.baseline, args.baseline_label)
    candidate = _participant(args.candidate, args.candidate_label)
    if args.size != 96 and any(Path(spec).suffix == ".npz"
                               for spec in (args.baseline, args.candidate)):
        parser.error("the calibrated vision controller requires --size 96")
    if baseline[0] == candidate[0]:
        parser.error("policy labels must differ")
    development = baseline[3] | candidate[3]
    if args.development_seeds:
        development.update(parse_seeds(args.development_seeds))
    if development & set(seeds):
        parser.error(f"evaluation seeds overlap training/validation: {sorted(development & set(seeds))}")
    args.out.mkdir(parents=True, exist_ok=False)
    config = {
        "baseline": args.baseline, "candidate": args.candidate,
        "baseline_label": baseline[0], "candidate_label": candidate[0],
        "seeds": seeds, "conditions": args.conditions, "size": args.size,
        "horizon": args.horizon, "split": args.split,
        "python": platform.python_version(), "platform": platform.platform(),
        "metaworld": version("metaworld"),
        "mujoco": mujoco.__version__, "numpy": np.__version__,
        "participant_observations": {
            participant[0]: (["privileged simulator state"] if participant[1] is None
                             else ["rgb", "proprio"])
            for participant in (baseline, candidate)
        },
        "privileged_telemetry": ["object_xyz", "goal_xyz", "success", "grasp_success"],
        "telemetry_role": "fault scheduling and scoring for learned policies; teachers additionally read simulator state",
        "development_seeds": sorted(development),
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in SOURCE_FILES
        },
        "model_sha256": {
            spec: hashlib.sha256(Path(spec).read_bytes()).hexdigest()
            for spec in (args.baseline, args.candidate)
            if spec not in ("upstream_teacher", "recovery_teacher")
        },
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    with PickPlaceSim(size=args.size, horizon=args.horizon) as sim:
        with (args.out / "episodes.jsonl").open("w") as file:
            for seed in seeds:
                for condition in args.conditions:
                    for label, policy, teacher_mode, _ in (baseline, candidate):
                        episode = run_episode(
                            sim, seed=seed, condition=condition, policy=policy,
                            policy_name=label, expert_mode=teacher_mode,
                            capture=seed in captured,
                        )
                        if seed in captured:
                            episode.save(args.out / "traces" / f"{condition}_{seed}_{label}.npz")
                        row = episode.row(split=args.split)
                        rows.append(row)
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                        file.flush()
                        print(f"{condition} seed={seed} {label}: "
                              f"success={episode.success} steps={episode.steps} "
                              f"event={episode.event_step}", flush=True)
    report = summarize_paired(
        rows, baseline=baseline[0], candidate=candidate[0], split=args.split,
        expected_seeds=seeds, expected_conditions=args.conditions,
        development_seeds=development,
    )
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not report["complete"]:
        raise SystemExit(f"Benchmark incomplete: {report['diagnostics']}")
    print(json.dumps({condition: group["paired_success_difference"]
                      for condition, group in report["conditions"].items()}, indent=2))


if __name__ == "__main__":
    main()
