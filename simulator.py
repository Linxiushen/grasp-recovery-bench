"""RGB/proprioception interface to a seeded Meta-World Sawyer pick-and-place task.

The marker denotes the upstream free-space target. Success uses Meta-World's
7 cm distance criterion. Neither a release nor a bin is part of this task.
Object coordinates are available only through expert_action and telemetry.
"""
from __future__ import annotations

import pickle
import warnings

import mujoco
import numpy as np
from metaworld.envs.sawyer_pick_place_v3 import SawyerPickPlaceEnvV3
from metaworld.policies.sawyer_pick_place_v3_policy import SawyerPickPlaceV3Policy
from metaworld.types import Task


class PickPlaceSim:
    def __init__(self, size: int = 96, camera: str = "corner2", horizon: int = 200):
        if size < 16 or horizon < 1:
            raise ValueError("size must be >=16 and horizon >=1")
        self.size = size
        self.horizon = horizon
        self._env = SawyerPickPlaceEnvV3(height=size, width=size)
        model = self._env.model
        obj = model.geom("objGeom")
        model.geom_matid[obj.id] = -1
        obj.rgba = [0.025, 0.95, 0.025, 1]
        model.site("goal").rgba = [0.02, 0.05, 1, 1]
        # Keep the benchmark camera name, but use a reproducible upright
        # fixed workspace view for training (the stock corner2 image is rolled).
        if camera == "corner2":
            self._camera = mujoco.MjvCamera()
            self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._camera.lookat[:] = [0.0, 0.735, 0.105]
            self._camera.distance = 0.73
            self._camera.azimuth = -90
            self._camera.elevation = -50
        else:
            self._camera = camera
        model.vis.quality.offsamples = 0
        self._renderer = mujoco.Renderer(model, height=size, width=size)
        self._policy = SawyerPickPlaceV3Policy()
        self.seed = None
        self._state = None
        self._step = 0
        self._info = {}
        self._forced_steps = 0
        self._fault_kind = None
        self._recovery_hover = False
        self._previously_grasped = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._renderer.close()
        self._env.close()

    def reset(self, seed: int):
        self.seed = int(seed)
        rng = np.random.default_rng(self.seed)
        space = self._env._random_reset_space
        while True:
            pose = rng.uniform(space.low, space.high)
            if np.linalg.norm(pose[:2] - pose[3:5]) >= 0.15:
                break
        # Same six coordinates as the environment's own task generator.
        task = Task(
            "pick-place-v3",
            pickle.dumps(dict(env_cls=SawyerPickPlaceEnvV3,
                              rand_vec=pose, partially_observable=False)),
        )
        self._env.set_task(task)
        self._state, _ = self._env.reset()
        self._step = 0
        self._forced_steps = 0
        self._fault_kind = None
        self._recovery_hover = False
        self._previously_grasped = False
        self._info = {}
        return self.observe()

    def render(self):
        self._renderer.update_scene(self._env.data, camera=self._camera)
        scene = self._renderer.scene
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = False
        return self._renderer.render()

    def observe(self):
        if self._state is None:
            raise RuntimeError("call reset first")
        return {"rgb": self.render(), "proprio": self._state[:4].astype(np.float32)}

    def telemetry(self):
        return {"object_xyz": self._state[4:7].copy(),
                "goal_xyz": self._state[-3:].copy(),
                "success": bool(self._info.get("success", False)),
                "grasp_success": bool(self._info.get("grasp_success", False)),
                "step": self._step}

    def expert_action(self, mode="recovery"):
        if mode not in {"recovery", "upstream"}:
            raise ValueError("expert mode must be recovery or upstream")
        # The privileged teacher may use object coordinates/contact as labels.
        # It never consults the external disturbance type or injection timer.
        if mode == "recovery":
            hand, openness, obj = self._state[:3], self._state[3], self._state[4:7]
            grasped = bool(self._info.get("grasp_success"))
            xy_dist = np.linalg.norm(hand[:2] - obj[:2])
            slipped = self._previously_grasped and not grasped and obj[2] < 0.045
            empty_close = obj[2] < 0.035 and xy_dist > 0.035 and openness < 0.8
            wedged = (obj[2] < 0.035 and openness < 0.42 and
                      hand[2] - obj[2] > 0.052)
            if empty_close or slipped or wedged:
                self._recovery_hover = True
                self._previously_grasped = False
            elif grasped:
                self._previously_grasped = True
            if self._recovery_hover:
                hover = obj + np.array([-0.005, 0.0, 0.11])
                if (openness < 0.94 or hand[2] < hover[2] - 0.015 or
                        xy_dist > 0.012):
                    action = np.r_[12.0 * (hover - hand), -1.0]
                    return np.clip(action, -1, 1).astype(np.float32)
                self._recovery_hover = False

        with warnings.catch_warnings():
            # Upstream emits a warning whenever its proportional controller
            # requests an action above 1. Clipping is expected by this env.
            warnings.filterwarnings("ignore", message="Constant(s)*.*may be too high.*")
            action = self._policy.get_action(self._state)
        return np.clip(action, -1, 1).astype(np.float32)

    def inject(self, kind: str, offset_xy=(0.065, 0.0), duration: int | None = None):
        """Impose a fault without advancing time. See observe() for new RGB.

        missed_grasp shifts the object by offset_xy, then holds the hand still
        and commands an empty close. dropped_object opens the fingers while the
        Cartesian setpoint is held still. The object subsequently obeys physics.
        Callers must check displacement/contact to establish a successful fault.
        """
        if self._state is None:
            raise RuntimeError("call reset first")
        if kind not in ("missed_grasp", "dropped_object"):
            raise ValueError(f"unknown fault {kind!r}")
        if self._forced_steps:
            raise RuntimeError("a fault is still active")
        steps = int(duration if duration is not None else
                    (8 if kind == "missed_grasp" else 12))
        if steps < 1:
            raise ValueError("duration must be positive")
        before = self._state[4:7].copy()
        if kind == "missed_grasp":
            delta = np.asarray(offset_xy, dtype=np.float64)
            if delta.shape != (2,) or not np.isfinite(delta).all():
                raise ValueError("offset_xy must be a finite 2-vector in metres")
            pos = before.copy()
            pos[:2] += delta
            self._env._set_obj_xyz(pos)
            mujoco.mj_forward(self._env.model, self._env.data)
            self._state = self._env._get_obs()
            _, self._info = self._env.evaluate_state(self._state, np.zeros(4))
        self._fault_kind = kind
        self._forced_steps = steps
        return {"kind": kind, "step": self._step, "duration": steps,
                "object_before": before.tolist(), "object_after": self._state[4:7].tolist()}

    def step(self, action):
        requested = np.asarray(action, dtype=np.float32)
        if requested.shape != (4,) or not np.isfinite(requested).all():
            raise ValueError("expected a finite [dx, dy, dz, grip] action")
        applied = np.clip(requested, -1, 1)
        fault_override = self._forced_steps > 0
        if fault_override:
            if self._fault_kind == "missed_grasp":
                applied[:] = [0, 0, 0, 1]
            else:
                applied[:] = [0, 0, 0, -1]
            self._forced_steps -= 1
        self._state, reward, terminated, truncated, self._info = self._env.step(applied)
        self._step += 1
        done = bool(terminated or truncated or self._step >= self.horizon)
        return self.observe(), float(reward), done, {
            "step": self._step,
            "applied_action": applied.tolist(),
            "fault_override": fault_override,
        }
