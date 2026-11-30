# LeRobot EnvHub adapter (Sawyer simulation)

This local EnvHub folder exposes the existing Meta-World Sawyer `pick-place-v3`
grasp-recovery task to LeRobot's simulation interface. It is **not** an SO-101
digital twin or a real-robot result. The camera uses the benchmark's fixed
96 x 96 view and color markers. Meta-World goal success means the object is
within 7 cm of a free-space target, without a release check.

The adapter is intended for a LeRobot policy trained for one RGB image, four
proprioceptive values, and four continuous actions. The `.pkl` and `.npz`
policies in this repository are not LeRobot `PreTrainedPolicy` checkpoints and
cannot be passed directly to `lerobot-eval`. Use the repository's own
`sim_recovery.benchmark` command to reproduce their reported results.

## Local smoke check

Install this repository as an editable package in a Python 3.12 environment,
then run from the repository root:

```bash
uv pip install --python .venv/bin/python -e .
.venv/bin/python integrations/lerobot_envhub/smoke.py
```

The smoke check exercises two Gymnasium vector suites, observation shapes,
and a fixed-step missed-grasp event. It does not require LeRobot. To use the
folder through LeRobot, install LeRobot in an environment that also has this
repository installed, then point EnvHub at the local folder:

```bash
lerobot-eval \
  --policy.path=<compatible-lerobot-checkpoint> \
  --env.type=envhub \
  --env.hub_path=./integrations/lerobot_envhub \
  --env.trust_remote_code=true \
  --env.make_env_kwargs='{"conditions":"clean,missed_grasp,dropped_object","size":96,"horizon":200}' \
  --eval.batch_size=1 --eval.n_episodes=50
```

`env.py` executes as code in the simulator process. Pin and inspect a revision
before using a published copy. A remote EnvHub Space would need the whole
`sim_recovery` Python package and its pinned dependencies in its simulator
image; this folder alone is a local integration, not a published Space.

## Contract and scoring

`make_env` returns a separate suite for each comma-separated condition. Valid
conditions are `clean`, `missed_grasp`, `dropped_object`,
`missed_grasp_large`, `missed_grasp_fixed`, and `dropped_object_late`. All suites
use the same task description, so the policy receives no condition label.
Observations contain only `pixels` and `agent_pos`; object coordinates,
contact state, goal coordinates, fault timers, and metrics are excluded.

At each step, `info["is_success"]` is Meta-World goal success and
`info["metrics"]` contains numeric `goal_success`, `fault_commanded`,
`fault_observed`, `regrasp_observed`, and `verified_regrasp_then_goal` values.
The last metric requires an observed physical fault, later contact-and-lift
regrasp, and then goal success. Rates averaged over all assigned episodes
include episodes where an approach-gated fault never triggered. To calculate
success conditional on a physical fault, divide summed verified recoveries by
summed `fault_observed`, not by all assigned episodes.

The adapter schedules and verifies faults with the same conditions as
`sim_recovery.episodes`. It injects a due fault immediately after a simulator
step, before returning the next observation to the policy. This corresponds
to the benchmark's pre-action injection at the next step. Fault scheduling
and scoring access simulator state, but the returned policy observation does
not. LeRobot evaluation has not been run here; no compatibility claim beyond
the documented EnvHub contract and the local smoke check is implied.
