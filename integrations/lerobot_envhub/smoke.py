"""Small local contract check; run from the repository root after installation."""

import numpy as np

from env import make_env, sim_settings
from sim_recovery.episodes import run_episode
from sim_recovery.simulator import PickPlaceSim


class ZeroPolicy:
    def act(self, rgb, proprio):
        return np.zeros(4, np.float32)


def main() -> None:
    suites = make_env(n_envs=1, conditions="clean,missed_grasp_fixed", horizon=26)
    fixed_metrics = None
    try:
        assert set(suites) == {"clean", "missed_grasp_fixed"}
        assert sim_settings("clean")["robot_type"] == "sawyer"
        for condition, tasks in suites.items():
            env = tasks[0]
            observations, _ = env.reset(seed=10000)
            assert set(observations) == {"pixels", "agent_pos"}
            assert observations["pixels"].shape == (1, 96, 96, 3)
            assert observations["agent_pos"].shape == (1, 4)
            assert env.single_observation_space.contains(
                {name: value[0] for name, value in observations.items()}
            )
            info = None
            for _ in range(26):
                _, _, terminated, truncated, info = env.step(np.zeros((1, 4), np.float32))
                if terminated[0] or truncated[0]:
                    break
            assert info is not None
            metrics = {name: float(values[0]) for name, values in info["metrics"].items()
                       if not name.startswith("_")}
            assert metrics["goal_success"] in (0.0, 1.0)
            assert metrics["verified_regrasp_then_goal"] in (0.0, 1.0)
            expected_fault = float(condition == "missed_grasp_fixed")
            assert metrics["fault_commanded"] == expected_fault, (condition, metrics)
            assert metrics["fault_observed"] == expected_fault, (condition, metrics)
            if condition == "missed_grasp_fixed":
                fixed_metrics = metrics
            print(f"{condition}: {metrics}")
    finally:
        for tasks in suites.values():
            for env in tasks.values():
                env.close()

    with PickPlaceSim(horizon=26) as sim:
        reference = run_episode(
            sim, seed=10000, condition="missed_grasp_fixed",
            policy=ZeroPolicy(), policy_name="zero", capture=False,
        )
    assert reference.intervention_step == reference.event_step == 23
    assert fixed_metrics is not None
    assert fixed_metrics["fault_commanded"] == float(reference.intervention_step is not None)
    assert fixed_metrics["fault_observed"] == float(reference.event_step is not None)
    assert fixed_metrics["verified_regrasp_then_goal"] == float(
        reference.success and reference.event_step is not None and reference.regrasp_step is not None
    )


if __name__ == "__main__":
    main()
