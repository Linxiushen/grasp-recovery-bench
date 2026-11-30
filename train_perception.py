"""Fit a pinhole camera from training-only simulated marker correspondences."""
import argparse
import json
from pathlib import Path

import numpy as np

from sim_recovery.episodes import parse_seeds, run_episode
from sim_recovery.simulator import PickPlaceSim
from sim_recovery.vision_controller import VisionController, blobs


def calibrate(sim, seeds):
    image_points, world_points, marker_features = [], [], []
    table_heights, goal_ys = [], []
    for seed in seeds:
        obs = sim.reset(seed)
        labels = sim.telemetry()
        # The blue sphere is unoccluded at reset and provides depth variation.
        _, goal = blobs(obs["rgb"])
        if goal is None:
            continue
        image_points.append(goal[:2])
        marker_features.append(VisionController.goal_features(goal))
        world_points.append(labels["goal_xyz"])
        goal_ys.append(labels["goal_xyz"][1])
        table_heights.append(labels["object_xyz"][2])
    if len(world_points) < 8:
        raise ValueError("camera fit requires at least eight visible training poses")
    # Homogeneous DLT fit followed by one linear least-squares refinement.
    rows = []
    for (u, v), xyz in zip(image_points, world_points):
        pos = np.r_[xyz, 1.0]
        rows.extend([np.r_[pos, np.zeros(4), -u * pos],
                     np.r_[np.zeros(4), pos, -v * pos]])
    mat = np.stack(rows)
    _, _, vt = np.linalg.svd(mat, full_matrices=False)
    projection = vt[-1].reshape(3, 4)
    z = np.c_[world_points, np.ones(len(world_points))] @ projection[2]
    weights = np.repeat(1 / abs(z), 2)
    _, _, vt = np.linalg.svd(mat * weights[:, None], full_matrices=False)
    features = np.stack(marker_features)
    penalty = np.eye(features.shape[1]) * 1e-3
    penalty[0, 0] = 0.0
    gram = np.einsum("ni,nj->ij", features, features)
    cross = np.einsum("ni,nj->ij", features, np.asarray(world_points))
    goal_weights = np.linalg.solve(gram + penalty, cross)
    return VisionController(vt[-1].reshape(3, 4), np.median(table_heights), np.median(goal_ys), goal_weights)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0:120")
    parser.add_argument("--eval-seeds", default="800:804")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with PickPlaceSim() as sim:
        policy = calibrate(sim, parse_seeds(args.seeds))
        np.savez(args.out, projection=policy.projection, table_z=policy.table_z, image_size=96,
                 camera="corner2",
                 typical_goal_y=policy.typical_goal_y,goal_weights=policy.goal_weights,train_seeds=parse_seeds(args.seeds))
        for seed in parse_seeds(args.eval_seeds):
            for condition in ("clean", "missed_grasp", "dropped_object"):
                ep = run_episode(sim, seed=seed, condition=condition, policy=policy,
                                 policy_name="camera_controller", capture=False)
                print(json.dumps(ep.row(split="dev"), default=str))
if __name__ == "__main__":
    main()
