"""Small RGB + proprioception imitation policy for a fixed tabletop camera.

Inference reads RGB pixels and four proprioceptive values. The visual features are
hand-engineered; the four action regressors are fitted to demonstration actions.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects, label

FORMAT_VERSION = "pick-place-visual-bc-v2"


def _component(mask: np.ndarray) -> np.ndarray:
    """Image-normalized center, box, and pixel area of the largest color blob."""
    labels, count = label(mask)
    if not count:
        return np.zeros(5, dtype=np.float32)
    counts = np.bincount(labels.ravel())[1:]
    component_id = int(counts.argmax() + 1)
    area = int(counts[component_id - 1])
    if area < 2:
        return np.zeros(5, dtype=np.float32)
    bounds = find_objects(labels)[component_id - 1]
    ys, xs = bounds
    rows, cols = np.nonzero(labels[bounds] == component_id)
    height, width = mask.shape
    return np.array([
        (cols.mean() + xs.start + 0.5) / width,
        (rows.mean() + ys.start + 0.5) / height,
        (xs.stop - xs.start) / width,
        (ys.stop - ys.start) / height,
        area / (height * width),
    ], dtype=np.float32)


# Calibration constants of the fixed experiment camera (look-at, distance,
# 45 degree vertical field of view). Also usable with an equivalently calibrated
# real camera; a changed setup needs new calibration, not new simulator truth.
_SIN_ELEV = np.sin(np.deg2rad(50.0))
_COS_ELEV = np.cos(np.deg2rad(50.0))
_FOCAL = .5 / np.tan(np.deg2rad(45.0) / 2)
_CAMERA = np.array([0, .735 + .73 * _COS_ELEV, .105 + .73 * _SIN_ELEV])


def _rays(uv: np.ndarray) -> np.ndarray:
    horiz = (.5 - uv[:, 0]) / _FOCAL
    vert = (.5 - uv[:, 1]) / _FOCAL
    return np.column_stack((horiz, -_COS_ELEV - vert * _SIN_ELEV,
                            -_SIN_ELEV + vert * _COS_ELEV))


def _relative_geometry(marks: np.ndarray, hand: np.ndarray) -> np.ndarray:
    rays = _rays(marks[:, :2])
    # Desk height plus the cylinder's half-height. The second hypothesis tracks
    # a held object one gripper-pad offset below the hand.
    table = _CAMERA + rays[0] * ((.020 - _CAMERA[2]) / rays[0, 2])
    held = _CAMERA + rays[0] * ((hand[2] - .04 - _CAMERA[2]) / rays[0, 2])
    # Targets occupy the far band of the desk. This prior only initializes the
    # estimate; component size gives independent monocular depth information.
    target = _CAMERA + rays[1] * ((.85 - _CAMERA[1]) / rays[1, 1])
    target_scale = np.clip(.02 * _FOCAL * np.sqrt(np.pi / max(marks[1, 4], .0001)), .45, 1.1)
    sphere = _CAMERA + rays[1] * target_scale
    delta_object = table - hand[:3]
    delta_object[0] -= .005
    return np.r_[delta_object, np.linalg.norm(delta_object[:2]), held - hand[:3],
                 target - hand[:3], sphere - hand[:3]]


class VisualFeatures:
    """Per-episode tracker. Persisted centers distinguish occlusion from motion."""
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._remembered = np.zeros((2, 5), dtype=np.float32)
        self._previous_proprio: np.ndarray | None = None

    def __call__(self, rgb: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        rgb = np.asarray(rgb)
        proprio = np.asarray(proprio, dtype=np.float32)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 6:
            raise ValueError("rgb must be a uint8 HWC image with 3 channels and sides >= 6")
        if proprio.shape != (4,) or not np.isfinite(proprio).all():
            raise ValueError("proprio must contain finite [hand_x, hand_y, hand_z, openness]")
        red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
        colors = (
            (green > 45) & (green > red + 25) & (green > blue + 25),
            (blue > 45) & (blue > red + 30) & (blue > green + 25),
        )
        current = np.stack([_component(mask) for mask in colors])
        visible = current[:, -1] > 0
        self._remembered[visible] = current[visible]
        # A small grid retains visual cues outside the two marked entities.
        h, w = rgb.shape[:2]
        ph, pw = h // 6, w // 6
        pooled = rgb[:6 * ph, :6 * pw].reshape(6, ph, 6, pw, 3).mean(axis=(1, 3)) / 255
        delta = (proprio - self._previous_proprio) if self._previous_proprio is not None else np.zeros(4)
        self._previous_proprio = proprio.copy()
        return np.concatenate((proprio, delta, visible, self._remembered.ravel(),
                               self._remembered[0, :2] - self._remembered[1, :2],
                               _relative_geometry(self._remembered, proprio), pooled.ravel())).astype(np.float32)


class VisualBCPolicy:
    def __init__(self, models: list, metadata: dict):
        self.models = models
        self.metadata = metadata
        self.features = VisualFeatures()

    def reset(self) -> None:
        self.features.reset()

    def act(self, rgb: np.ndarray, proprio: np.ndarray) -> np.ndarray:
        features = self.features(rgb, proprio).reshape(1, -1)
        values = [model.predict(features)[0] for model in self.models]
        return np.clip(values, -1, 1).astype(np.float32)

    def __call__(self, observation: dict[str, np.ndarray]) -> np.ndarray:
        return self.act(observation["rgb"], observation["proprio"])


def load_policy(path: str | Path) -> VisualBCPolicy:
    """Load a trusted local model from this trainer (pickle is executable)."""
    with Path(path).open("rb") as file:
        payload = pickle.load(file)
    if payload.get("format") != FORMAT_VERSION or len(payload["models"]) != 4:
        raise ValueError("Unrecognized policy format")
    return VisualBCPolicy(payload["models"], payload["metadata"])
