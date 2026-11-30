# Grasp Recovery Bench v0.1.0

First public, simulation-only release of the Meta-World Sawyer grasp-recovery
study. It includes benchmark code, frozen models, per-episode logs, paired
reports, two uncut side-by-side videos, an interactive results page and a local
LeRobot EnvHub adapter.

## Verified result

Four policies completed six conditions on the same 50 held-out seeds, for
1,200 episodes. Recovery-data behavior cloning achieved strict regrasp and goal
success on 21/50 assigned missed-grasp episodes and 34/50 assigned dropped-object
episodes, versus 0/50 for clean-only behavior cloning in both conditions.
Clean-task goal success was 48/50 versus 45/50; the conservative 95% interval
for the paired difference crosses zero. A separate 4-pixel camera shift reduced
the visual controller's clean-task goal success from 20/20 to 1/20.

## Scope

Meta-World goal success is object proximity to a target within 7 cm. It does
not verify release into a bin. There is no physical robot, SO-101 digital twin,
or sim-to-real result. The EnvHub adapter passed local Gymnasium checks, but
`lerobot-eval` has not been run with a compatible LeRobot checkpoint.

Start with [README.md](README.md) for reproduction, [RESULTS.md](RESULTS.md)
for the complete result table, and [CONTRIBUTING.md](CONTRIBUTING.md) for
contribution guidelines.
