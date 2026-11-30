"""Train a CPU visual behavior-cloning baseline from complete episode NPZs.

python -m sim_recovery.train --data DATA --out MODEL.pkl --mode mixed
Episodes require rgb[T,H,W,3], proprio[T,4], action[T,4], applied_action[T,4], scalar seed and
scalar condition. Point --data at an episodes collector output with manifest.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .policy import FORMAT_VERSION, VisualFeatures


@dataclass(frozen=True)
class Episode:
    path: Path
    seed: int
    condition: str


def seed_split(seeds: set[int], split_seed: int, val_fraction: float) -> set[int]:
    if not 0 < val_fraction < 1 or len(seeds) < 2:
        raise ValueError("need at least two distinct seeds and 0 < val_fraction < 1")
    ranked = sorted(seeds, key=lambda s: hashlib.sha256(f"{split_seed}:{s}".encode()).digest())
    count = min(len(ranked) - 1, max(1, round(len(ranked) * val_fraction)))
    return set(ranked[:count])


BASE_CONDITIONS = frozenset(("clean", "missed_grasp", "dropped_object"))


def discover_episodes(directory: Path) -> list[Episode]:
    manifest = json.loads((directory / "manifest.json").read_text())
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("expected a nonempty collector manifest")
    episodes = []
    for row in manifest:
        seed, condition = row["seed"], row["condition"]
        if type(seed) is not int or condition not in BASE_CONDITIONS:
            raise ValueError(f"invalid development seed/condition in manifest: {seed!r}/{condition!r}")
        if row["split"] != "train" or row["policy"] != "recovery_teacher":
            raise ValueError("only training-split expert demonstrations may train BC")
        path = directory / f"{condition}_{seed:06d}.npz"
        episodes.append(Episode(path, seed, condition))
    listed = {ep.path for ep in episodes}
    if len(episodes) != len(listed):
        raise ValueError("duplicate seed/condition entries in training manifest")
    found = set(directory.rglob("*.npz"))
    if listed != found:
        raise ValueError(f"training manifest/file mismatch: extra={sorted(found - listed)}, missing={sorted(listed - found)}")
    # Keep the input ordering independent of collection scheduling.
    return sorted(episodes, key=lambda ep: ep.path)


def read_episode(ep: Episode) -> tuple[np.ndarray, np.ndarray, int]:
    with np.load(ep.path, allow_pickle=False) as data:
        if (int(data["seed"].item()), str(data["condition"].item()), str(data["policy"].item())) != (
            ep.seed, ep.condition, "recovery_teacher"
        ):
            raise ValueError(f"{ep.path}: archive identity disagrees with manifest")
        rgb = data["rgb"]
        prop = data["proprio"].astype(np.float32)
        requested = data["action"].astype(np.float32)
        if "applied_action" not in data or "fault_override" not in data:
            raise ValueError(f"{ep.path}: old command-only dataset; recollect to obtain applied actions")
        applied = data["applied_action"].astype(np.float32)
        overridden = data["fault_override"]
    if not len(rgb) or prop.shape != (len(rgb), 4) or requested.shape != prop.shape or applied.shape != prop.shape:
        raise ValueError(f"{ep.path}: expected nonempty aligned arrays")
    if overridden.shape != (len(rgb),) or overridden.dtype != np.bool_:
        raise ValueError(f"{ep.path}: fault_override must be one boolean per step")
    for action in (requested, applied):
        if not np.isfinite(action).all() or np.max(np.abs(action)) > 1.00001:
            raise ValueError(f"{ep.path}: actions must be finite and in [-1, 1]")
    extract = VisualFeatures()
    features = np.stack([extract(frame, hand) for frame, hand in zip(rgb, prop)])
    use = ~overridden
    if not np.allclose(applied[use], requested[use], rtol=0, atol=1e-6):
        raise ValueError(f"{ep.path}: applied and requested commands disagree on controllable frames")
    if not use.any():
        raise ValueError(f"{ep.path}: no autonomous demonstration steps")
    return features[use], applied[use], int((~use).sum())


def train(data_dir: Path, out: Path, mode: str, iterations: int = 100,
          frame_budget: int = 0, split_seed: int = 73, val_fraction: float = .2,
          threads: int = 2) -> dict:
    if mode not in ("mixed", "clean") or iterations < 1 or frame_budget < 0 or threads < 1:
        raise ValueError("invalid mode, iterations, frame budget, or thread count")
    episodes = discover_episodes(data_dir)
    val_seeds = seed_split({ep.seed for ep in episodes}, split_seed, val_fraction)
    val_eps = [ep for ep in episodes if ep.seed in val_seeds]
    train_eps = [ep for ep in episodes if ep.seed not in val_seeds and (mode == "mixed" or ep.condition == "clean")]
    if not train_eps:
        raise ValueError(f"no {mode} training episodes in {data_dir}")
    train_x, train_y, train_skipped = zip(*(read_episode(ep) for ep in train_eps))
    x, y = np.concatenate(train_x), np.concatenate(train_y)
    available = len(y)
    if frame_budget:
        if frame_budget > available:
            raise ValueError(f"requested {frame_budget} distinct frames, only {available} available")
        indices = np.sort(np.random.default_rng(split_seed).choice(available, frame_budget, replace=False))
        x, y = x[indices], y[indices]

    validations = [(ep, *read_episode(ep)) for ep in val_eps]
    models = []
    errors: dict[str, list] = {}
    with threadpool_limits(limits=threads):
        for axis in range(4):
            regressor = HistGradientBoostingRegressor(
                max_iter=iterations, max_leaf_nodes=31, learning_rate=.1,
                min_samples_leaf=8, l2_regularization=.01, early_stopping=False,
                random_state=split_seed,
            )
            regressor.fit(x, y[:, axis])
            models.append(regressor)
        for ep, features, actions, _ in validations:
            predicted = np.column_stack([model.predict(features) for model in models]).clip(-1, 1)
            errors.setdefault(ep.condition, []).append(np.abs(predicted - actions))

    metadata = {
        "format": FORMAT_VERSION, "mode": mode, "split_seed": split_seed,
        "sklearn_version": sklearn.__version__, "numpy_version": np.__version__,
        "inputs": ["RGB fixed-camera image", "hand xyz in meters", "gripper openness"],
        "architecture": "Engineered color components with fixed-camera projection and pooled RGB, finite differences of proprioception, four learned histogram gradient boosting action regressors",
        "train_episode_count_by_condition": dict(Counter(ep.condition for ep in train_eps)),
        "validation_episode_count_by_condition": dict(Counter(ep.condition for ep in val_eps)),
        "train_seeds": sorted({ep.seed for ep in train_eps}), "validation_seeds": sorted(val_seeds),
        "train_frames_available": available, "train_frames_used": len(y),
        "excluded_overridden_train_frames": sum(train_skipped),
        "excluded_overridden_validation_frames": sum(item[3] for item in validations),
        "label_source": "applied_action on controllable steps; all fault_override steps excluded",
        "data_manifest_sha256": hashlib.sha256((data_dir / "manifest.json").read_bytes()).hexdigest(),
        "boosting_rounds_per_output": iterations,
        "offline_validation": {condition: {
            "frames": sum(len(e) for e in sequences),
            "mae_per_action": np.concatenate(sequences).mean(axis=0).tolist(),
        } for condition, sequences in errors.items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            pickle.dump({"format": FORMAT_VERSION, "models": models, "metadata": metadata}, temp)
            temp.flush()
            os.fsync(temp.fileno())
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise
    os.replace(temporary_path, out)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("clean", "mixed"), required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--frame-budget", type=int, default=0, help="subsample this many distinct train frames; 0 uses every frame")
    parser.add_argument("--split-seed", type=int, default=73)
    parser.add_argument("--val-fraction", type=float, default=.2)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    report = train(args.data, args.out, args.mode, args.iterations, args.frame_budget,
                   args.split_seed, args.val_fraction, args.threads)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
