"""Episode collection and fault scheduling shared by training and evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sim_recovery.simulator import PickPlaceSim


CONDITIONS = (
    "clean",
    "missed_grasp",
    "dropped_object",
    "missed_grasp_large",
    "missed_grasp_fixed",
    "dropped_object_late",
)


@dataclass
class Episode:
    seed: int
    condition: str
    policy: str
    rgb: np.ndarray
    proprio: np.ndarray
    action: np.ndarray
    applied_action: np.ndarray
    fault_override: np.ndarray
    object_xyz: np.ndarray
    goal_xyz: np.ndarray
    success: bool
    steps: int
    intervention_step: int | None
    event_step: int | None
    success_step: int | None
    regrasp_step: int | None
    event_facts: dict[str, Any]
    fault_override_steps: int

    def row(self, split: str = "test") -> dict[str, Any]:
        return {
            "seed": self.seed,
            "condition": self.condition,
            "policy": self.policy,
            "split": split,
            "success": self.success,
            "steps": self.steps,
            "intervention_step": self.intervention_step,
            "event_step": self.event_step,
            "success_step": self.success_step,
            "regrasp_step": self.regrasp_step,
            "fault_override_steps": self.fault_override_steps,
            "event_facts": self.event_facts,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            rgb=self.rgb,
            proprio=self.proprio,
            action=self.action,
            applied_action=self.applied_action,
            fault_override=self.fault_override,
            object_xyz=self.object_xyz,
            goal_xyz=self.goal_xyz,
            seed=np.int64(self.seed),
            condition=np.asarray(self.condition),
            policy=np.asarray(self.policy),
            success=np.bool_(self.success),
            intervention_step=np.int64(-1 if self.intervention_step is None else self.intervention_step),
            event_step=np.int64(-1 if self.event_step is None else self.event_step),
            success_step=np.int64(-1 if self.success_step is None else self.success_step),
        )


def _fault_due(condition: str, obs: dict[str, np.ndarray], telemetry: dict[str, Any]) -> bool:
    if condition == "missed_grasp_fixed":
        return telemetry["step"] == 23
    if condition.startswith("missed_grasp"):
        hand = obs["proprio"][:3]
        obj = np.asarray(telemetry["object_xyz"])
        return bool(
            np.linalg.norm(hand[:2] - obj[:2]) < 0.025
            and hand[2] <= 0.09
            and obj[2] < 0.035
        )
    if condition.startswith("dropped_object"):
        min_height = 0.12 if condition == "dropped_object_late" else 0.055
        return bool(telemetry["grasp_success"] and telemetry["object_xyz"][2] >= min_height)
    return False


def _offset(seed: int, condition: str) -> tuple[float, float]:
    # Deterministic across policies, with different directions across seeds.
    direction = ((seed * 0x9E3779B1) & 3) * np.pi / 2
    distance = 0.09 if condition == "missed_grasp_large" else 0.065
    return (float(distance * np.cos(direction)), float(distance * np.sin(direction)))


def run_episode(
    sim: PickPlaceSim,
    *,
    seed: int,
    condition: str,
    policy: Any = None,
    policy_name: str = "recovery_teacher",
    capture: bool = True,
    expert_mode: str = "recovery",
) -> Episode:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    if policy is not None and hasattr(policy, "reset"):
        policy.reset()
    obs = sim.reset(seed)
    rgbs: list[np.ndarray] = []
    proprios: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    applied_actions: list[np.ndarray] = []
    overrides: list[bool] = []
    objects: list[np.ndarray] = []
    goals: list[np.ndarray] = []
    intervention_step = None
    event_step = None
    success_step = None
    regrasp_step = None
    event_facts: dict[str, Any] = {}
    loss_seen = False
    pre_drop_z = None
    success = False
    steps = 0
    fault_override_steps = 0

    for step in range(sim.horizon):
        truth = sim.telemetry()
        if intervention_step is None and condition != "clean" and _fault_due(condition, obs, truth):
            fault = "missed_grasp" if condition.startswith("missed_grasp") else "dropped_object"
            kwargs = {"offset_xy": _offset(seed, condition)} if fault == "missed_grasp" else {}
            event_facts = sim.inject(fault, **kwargs)
            intervention_step = step
            if fault == "dropped_object":
                pre_drop_z = float(truth["object_xyz"][2])
            obs = sim.observe()
            truth = sim.telemetry()
            if fault == "missed_grasp":
                before = np.asarray(event_facts["object_before"])
                after = np.asarray(event_facts["object_after"])
                if np.linalg.norm(after[:2] - before[:2]) >= 0.04 and not truth["grasp_success"]:
                    event_step = step
                    loss_seen = True

        if policy is None:
            action = sim.expert_action(mode=expert_mode)
        else:
            action = policy.act(obs["rgb"], obs["proprio"])
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (4,) or not np.all(np.isfinite(action)):
            raise ValueError(f"Policy returned invalid action at seed={seed}, step={step}")
        action = np.clip(action, -1.0, 1.0)
        if capture:
            rgbs.append(np.array(obs["rgb"], copy=True))
            proprios.append(np.array(obs["proprio"], copy=True))
            actions.append(action.copy())
            objects.append(np.array(truth["object_xyz"], copy=True))
            goals.append(np.array(truth["goal_xyz"], copy=True))
        obs, _, done, info = sim.step(action)
        fault_override_steps += int(info["fault_override"])
        if capture:
            applied_actions.append(np.asarray(info["applied_action"], dtype=np.float32))
            overrides.append(bool(info["fault_override"]))
        steps = step + 1
        truth = sim.telemetry()
        if intervention_step is not None and condition.startswith("dropped_object"):
            if not truth["grasp_success"]:
                loss_seen = True
            if event_step is None and loss_seen and pre_drop_z is not None:
                fell = truth["object_xyz"][2] <= pre_drop_z - 0.015
                separated = np.linalg.norm(obs["proprio"][:3] - truth["object_xyz"]) >= 0.075
                if fell or separated:
                    event_step = steps
        if event_step is not None and loss_seen and regrasp_step is None and truth["grasp_success"]:
            if steps > event_step:
                regrasp_step = steps
        if truth["success"]:
            success = True
            success_step = steps
            break
        if done:
            break

    size = sim.size
    return Episode(
        seed=seed,
        condition=condition,
        policy=policy_name,
        rgb=np.stack(rgbs) if rgbs else np.empty((0, size, size, 3), dtype=np.uint8),
        proprio=np.stack(proprios) if proprios else np.empty((0, 4), dtype=np.float32),
        action=np.stack(actions) if actions else np.empty((0, 4), dtype=np.float32),
        applied_action=np.stack(applied_actions) if applied_actions else np.empty((0, 4), dtype=np.float32),
        fault_override=np.asarray(overrides, dtype=np.bool_),
        object_xyz=np.stack(objects) if objects else np.empty((0, 3), dtype=np.float32),
        goal_xyz=np.stack(goals) if goals else np.empty((0, 3), dtype=np.float32),
        success=success,
        steps=steps,
        intervention_step=intervention_step,
        event_step=event_step,
        success_step=success_step,
        regrasp_step=regrasp_step,
        event_facts=event_facts,
        fault_override_steps=fault_override_steps,
    )


def parse_seeds(value: str) -> list[int]:
    seeds = []
    for token in value.split(","):
        if not token:
            raise ValueError("Seed list contains an empty item")
        if ":" in token:
            parts = [int(part) for part in token.split(":")]
            if len(parts) not in (2, 3):
                raise ValueError("Seed range must be start:stop[:step]")
            seeds.extend(range(*parts))
        else:
            seeds.append(int(token))
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect paired expert episodes")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", default="0:100")
    parser.add_argument("--conditions", nargs="+", default=["clean", "missed_grasp", "dropped_object"])
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--horizon", type=int, default=200)
    args = parser.parse_args()
    seeds = parse_seeds(args.seeds)
    rows = []
    with PickPlaceSim(size=args.size, horizon=args.horizon) as sim:
        for seed in seeds:
            for condition in args.conditions:
                episode = run_episode(sim, seed=seed, condition=condition)
                episode.save(args.out / f"{condition}_{seed:06d}.npz")
                row = episode.row(split="train")
                rows.append(row)
                print(json.dumps(row, default=str), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "manifest.json").write_text(json.dumps(rows, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
