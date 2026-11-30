"""Build the static result explorer from committed benchmark reports."""

from __future__ import annotations

import json
from pathlib import Path
from shutil import copy2


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "2026-11-30"
DOCS = ROOT / "docs"

CONDITIONS = [
    ("missed_grasp", "Missed grasp", "Object moved 6.5 cm during the first near-grasp approach"),
    ("dropped_object", "Object dropped", "Gripper forced open after the object was lifted"),
    ("missed_grasp_large", "Larger miss", "Object moved 9 cm during the first near-grasp approach"),
    ("missed_grasp_fixed", "Fixed-time miss", "Object moved at step 23 for every policy"),
    ("dropped_object_late", "Later drop", "Gripper forced open only after a higher lift"),
    ("clean", "No fault", "Undisturbed pick and move to the target"),
]

POLICIES = [
    ("bc_clean", "BC · clean only"),
    ("bc_mixed", "BC · with recovery"),
    ("vision_controller", "Visual controller"),
    ("recovery_teacher", "Privileged teacher"),
]


def build() -> dict:
    bc = json.loads((RESULTS / "bc-clean-vs-mixed" / "report.json").read_text())
    teacher = json.loads((RESULTS / "teacher-vs-vision" / "report.json").read_text())
    stress = json.loads((RESULTS / "robustness-shift4" / "report.json").read_text())
    if not all(report["complete"] for report in (bc, teacher, stress)):
        raise ValueError("all source reports must be complete")
    conditions = []
    for key, label, description in CONDITIONS:
        policies = {}
        for policy, title in POLICIES:
            source = bc if policy.startswith("bc_") else teacher
            metrics = source["conditions"][key]["policies"][policy]
            policies[policy] = {
                "label": title,
                "goal": metrics["success"],
                "faults": metrics.get("event_triggered"),
                "strict": metrics.get("verified_regrasp_then_goal_given_event"),
            }
        delta = bc["conditions"][key].get("paired_verified_regrasp_then_goal_difference")
        conditions.append({
            "id": key,
            "label": label,
            "description": description,
            "policies": policies,
            "bc_delta": delta,
            "source": "https://github.com/Linxiushen/grasp-recovery-bench/tree/main/results/2026-11-30",
        })
    return {
        "title": "Grasp Recovery Bench",
        "scope": "Meta-World Sawyer pick-place-v3 · simulation only",
        "seed_count": 50,
        "episode_count": 1200,
        "conditions": conditions,
        "robustness": {
            key: {name: group["policies"][name]["success"]
                  for name in ("vision_nominal", "vision_shift_x4")}
            for key, group in stress["conditions"].items()
        },
        "videos": [
            {"src": "media/demo_clean_vs_mixed_missed_10003.mp4",
             "label": "Clean-only BC vs recovery BC", "seed": 10003},
            {"src": "media/demo_bc_vs_vision_missed_10000.mp4",
             "label": "Recovery BC vs visual controller", "seed": 10000},
        ],
    }


def main() -> None:
    DOCS.mkdir(exist_ok=True)
    (DOCS / "media").mkdir(exist_ok=True)
    (DOCS / "data.json").write_text(json.dumps(build(), indent=2, allow_nan=False) + "\n")
    for name in ("demo_clean_vs_mixed_missed_10003.mp4",
                 "demo_bc_vs_vision_missed_10000.mp4"):
        copy2(RESULTS / name, DOCS / "media" / name)


if __name__ == "__main__":
    main()
