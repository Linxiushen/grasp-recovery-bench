"""LeRobot EnvHub adapter for the simulated Sawyer grasp-recovery task."""

from __future__ import annotations

from functools import partial

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim_recovery.episodes import CONDITIONS, _fault_due, _offset
from sim_recovery.simulator import PickPlaceSim


def sim_settings(task: str, size: int = 96, **kwargs) -> dict:
    """Describe the same Sawyer observation and action contract for every condition."""
    if task not in CONDITIONS:
        raise ValueError(f"Unknown grasp-recovery condition: {task}")
    return {
        "fps": 80,
        "control_mode": "delta",
        "semantics": "sawyer-grasp-recovery-delta-v1",
        "robot_type": "sawyer",
        "state_names": ("eef.x", "eef.y", "eef.z", "gripper.opening"),
        "action_names": ("eef.delta.x", "eef.delta.y", "eef.delta.z", "gripper.command"),
        "features": {
            "observation.image": (size, size, 3),
            "observation.state": (4,),
            "action": (4,),
        },
    }


class GraspRecoveryEnv(gym.Env):
    """One condition of the Meta-World Sawyer pick-place recovery benchmark."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 80}

    def __init__(self, condition: str = "clean", size: int = 96, horizon: int = 200):
        super().__init__()
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown grasp-recovery condition: {condition}")
        if size < 16 or horizon < 1:
            raise ValueError("size must be >= 16 and horizon must be positive")
        self.condition = condition
        self.size = size
        self.horizon = horizon
        self._max_episode_steps = horizon
        self.task_description = "Move the green object to the blue target."
        self.observation_space = spaces.Dict(
            {
                "pixels": spaces.Box(0, 255, (size, size, 3), np.uint8),
                "agent_pos": spaces.Box(-10.0, 10.0, (4,), np.float32),
            }
        )
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self._sim: PickPlaceSim | None = None
        self._seed: int | None = None
        self._intervention_step: int | None = None
        self._event_step: int | None = None
        self._regrasp_step: int | None = None
        self._pre_drop_z: float | None = None
        self._loss_seen = False
        self._finished = False

    @staticmethod
    def _observation(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {"pixels": raw["rgb"], "agent_pos": raw["proprio"]}

    def _metrics(self, success: bool) -> dict[str, float]:
        return {
            "goal_success": float(success),
            "fault_commanded": float(self._intervention_step is not None),
            "fault_observed": float(self._event_step is not None),
            "regrasp_observed": float(self._regrasp_step is not None),
            "verified_regrasp_then_goal": float(
                success and self._event_step is not None and self._regrasp_step is not None
            ),
        }

    def _maybe_inject(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        assert self._sim is not None and self._seed is not None
        if self._intervention_step is not None or self.condition == "clean":
            return raw
        truth = self._sim.telemetry()
        if not _fault_due(self.condition, raw, truth):
            return raw
        fault = "missed_grasp" if self.condition.startswith("missed_grasp") else "dropped_object"
        kwargs = {"offset_xy": _offset(self._seed, self.condition)} if fault == "missed_grasp" else {}
        if fault == "dropped_object":
            self._pre_drop_z = float(truth["object_xyz"][2])
        facts = self._sim.inject(fault, **kwargs)
        self._intervention_step = int(truth["step"])
        raw = self._sim.observe()
        if fault == "missed_grasp":
            before = np.asarray(facts["object_before"])
            after = np.asarray(facts["object_after"])
            if np.linalg.norm(after[:2] - before[:2]) >= 0.04 and not self._sim.telemetry()["grasp_success"]:
                self._event_step = self._intervention_step
                self._loss_seen = True
        return raw

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Use make_env options to configure a grasp-recovery suite")
        if self._sim is None:
            # MuJoCo rendering resources are created inside the worker on first reset.
            self._sim = PickPlaceSim(size=self.size, horizon=self.horizon)
        self._seed = int(seed if seed is not None else self.np_random.integers(0, 2**32))
        self._intervention_step = None
        self._event_step = None
        self._regrasp_step = None
        self._pre_drop_z = None
        self._loss_seen = False
        self._finished = False
        raw = self._maybe_inject(self._sim.reset(self._seed))
        return self._observation(raw), {"is_success": False, "metrics": self._metrics(False)}

    def step(self, action: np.ndarray):
        if self._sim is None or self._seed is None:
            raise RuntimeError("Call reset before step")
        if self._finished:
            raise RuntimeError("Call reset after the episode ends")
        raw, reward, done, _ = self._sim.step(action)
        truth = self._sim.telemetry()
        steps = int(truth["step"])
        if self._intervention_step is not None and self.condition.startswith("dropped_object"):
            if not truth["grasp_success"]:
                self._loss_seen = True
            if self._event_step is None and self._loss_seen and self._pre_drop_z is not None:
                fell = truth["object_xyz"][2] <= self._pre_drop_z - 0.015
                separated = np.linalg.norm(raw["proprio"][:3] - truth["object_xyz"]) >= 0.075
                if fell or separated:
                    self._event_step = steps
        if (
            self._event_step is not None
            and self._loss_seen
            and self._regrasp_step is None
            and truth["grasp_success"]
            and steps > self._event_step
        ):
            self._regrasp_step = steps
        success = bool(truth["success"])
        self._finished = bool(done or success)
        if not self._finished:
            raw = self._maybe_inject(raw)
        info = {"is_success": success, "metrics": self._metrics(success)}
        return self._observation(raw), reward, success, self._finished and not success, info

    def render(self) -> np.ndarray:
        if self._sim is None:
            raise RuntimeError("Call reset before render")
        return self._sim.render()

    def close(self) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None


def make_env(
    n_envs: int = 1,
    use_async_envs: bool = False,
    conditions: str = "clean",
    size: int = 96,
    horizon: int = 200,
):
    """Return one LeRobot evaluation suite per requested fault condition."""
    if not isinstance(n_envs, int) or n_envs < 1:
        raise ValueError("n_envs must be a positive integer")
    selected = [name.strip() for name in conditions.split(",")]
    if not selected or any(name not in CONDITIONS for name in selected) or len(set(selected)) != len(selected):
        raise ValueError(f"conditions must be unique names from {CONDITIONS}")
    vector_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {
        condition: {
            0: vector_cls([partial(GraspRecoveryEnv, condition, size, horizon) for _ in range(n_envs)])
        }
        for condition in selected
    }
