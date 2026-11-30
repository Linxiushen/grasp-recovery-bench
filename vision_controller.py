"""Single RGB camera calibration and closed-loop teaching-table controller."""
from pathlib import Path

import numpy as np


def blobs(rgb):
    """Mean pixel position and area of the green object and the blue goal."""
    red, green, blue = np.asarray(rgb, dtype=np.int16).transpose(2, 0, 1)
    results = []
    for mask in ((green > 1.7 * red) & (green > 1.7 * blue) & (green > 60),
                 (blue > 1.7 * red) & (blue > 1.7 * green) & (blue > 60)):
        rows, cols = np.nonzero(mask)
        results.append(None if len(rows) < 3 else np.array([cols.mean(), rows.mean(), len(rows)]))
    return results


class VisionController:
    """Learned camera projection with a hand-written grasp and retry controller.

    All inputs at runtime are RGB images and end-effector proprioception.
    Gripper approach assumes a horizontal tabletop at the calibrated height.
    """
    def __init__(self, projection, table_z, typical_goal_y, goal_weights=None):
        self.projection = projection
        self.goal_weights = goal_weights
        self.table_z = float(table_z)
        self.typical_goal_y = float(typical_goal_y)
        self.reset()

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(data["projection"], data["table_z"], data["typical_goal_y"],
                       data["goal_weights"] if "goal_weights" in data else None)

    @staticmethod
    def goal_features(goal):
        # A fixed-radius sphere appears larger when closer to the camera.
        u, v, area = goal
        x, y, depth = (u - 48) / 48, (v - 48) / 48, 7.0 / np.sqrt(area) - 1.0
        return np.array([1, x, y, depth, x*x, x*y, x*depth, y*y, y*depth, depth*depth])

    def estimate_goal(self, marker):
        if self.goal_weights is None:
            return self.backproject(marker[:2], 1, self.typical_goal_y)
        return self.goal_features(marker) @ self.goal_weights

    def reset(self):
        self.stage = "approach"
        self.stage_steps = 0
        self.pick_xy = None
        self.goal = None

    def switch(self, stage):
        self.stage = stage
        self.stage_steps = 0

    def backproject(self, image_xy, axis, coordinate):
        p = self.projection
        eq = p[:2] - image_xy[:, None] * p[2]
        unknown = [i for i in range(3) if i != axis]
        out = np.empty(3)
        out[axis] = coordinate
        out[unknown] = np.linalg.solve(eq[:, unknown], -eq[:, 3] - eq[:, axis] * coordinate)
        return out

    def project(self, xyz):
        projected = self.projection @ np.r_[xyz, 1.0]
        return projected[:2] / projected[2]

    def act(self, rgb, proprio):
        if np.shape(rgb) != (96, 96, 3):
            raise ValueError("camera calibration requires 96x96 RGB with simulator camera corner2")
        obj, goal = blobs(rgb)
        hand = np.asarray(proprio[:3])
        openness = float(proprio[3])
        if self.goal is None and goal is not None:
            self.goal = self.estimate_goal(goal)
        if obj is not None:
            ground_position = self.backproject(obj[:2], 2, self.table_z)
            ground_xy = ground_position[:2]
        else:
            ground_xy = None
        self.stage_steps += 1
        if self.pick_xy is None and ground_xy is not None:
            self.pick_xy = ground_xy.copy()
        if self.pick_xy is None or self.goal is None:
            return np.array([0.0, 0.0, .3, -1.0], np.float32)
        # Only large apparent jumps while low count as slips, since the gripper
        # occludes part of the object and can bias its centroid by a few pixels.
        if self.stage in ("approach", "descend") and ground_xy is not None:
            if np.linalg.norm(ground_xy - self.pick_xy) > .034:
                self.pick_xy = ground_xy.copy()
                self.switch("approach")
            elif self.stage == "approach" and obj[2] >= 16:
                self.pick_xy = .7 * self.pick_xy + .3 * ground_xy
        xy = self.pick_xy + [-.005, 0.0]
        if self.stage == "approach":
            # Lift vertically before translating to a shifted object.
            approach_xy = hand[:2] if hand[2] < .100 else xy
            target = np.r_[approach_xy, self.table_z + .105]
            grip = -1.0
            if np.linalg.norm(xy - hand[:2]) < .012 and openness > .91 and abs(target[2]-hand[2]) < .021:
                self.switch("descend")
        elif self.stage == "descend":
            target = np.r_[xy, self.table_z + .025]
            grip = -1.0
            if hand[2] < self.table_z + .049 and np.linalg.norm(xy - hand[:2]) < .020:
                self.switch("close")
        elif self.stage == "close":
            target = np.r_[xy, self.table_z + .025]
            grip = 1.0
            if openness < .53:
                self.switch("lift")
        elif self.stage == "lift":
            target = np.r_[xy, .155]
            grip = 1.0
            if hand[2] > .125:
                self.switch("carry")
        else:
            target = self.goal + [0.0, 0.0, .035]
            grip = 1.0
        # The gripper unexpectedly reopening during a commanded lift is an
        # observable signal even if the wrist briefly occludes the green object.
        if self.stage in ("lift", "carry") and openness > .79:
            if ground_xy is not None:
                self.pick_xy = ground_xy.copy()
            self.switch("approach")
        if self.stage in ("lift", "carry") and obj is not None and hand[2] > .095:
            expected = self.project(hand + np.array([.004, 0.0, -.038]))
            if np.linalg.norm(obj[:2] - expected) > 8.0:
                self.pick_xy = ground_xy.copy()
                self.switch("approach")
        return np.clip(np.r_[12 * (target - hand), grip], -1, 1).astype(np.float32)
