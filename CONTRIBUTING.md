# Contributing

This repository measures recovery in one marked Meta-World Sawyer task. Small,
testable changes are useful, especially new camera or appearance perturbations,
independent policies, and checks of the recovery event logic.

## Before a pull request

1. Open an issue describing the behavior or measurement you want to change.
   Include the condition, seed, policy, expected result and actual result when
   reporting a bug.
2. Install the project and run `python -m unittest discover -s tests -v` and
   `python -m sim_recovery.smoke_simulator`. The EnvHub adapter has a separate
   `python integrations/lerobot_envhub/smoke.py` contract check.
3. For evaluation changes, report all assigned-seed outcomes, physical-fault
   exposure, strict regrasp-then-goal, and goal proximity separately. Include
   the seed list, model and source hashes, and any development seeds used to
   tune the method. Do not select a showcase seed before scoring.

Keep `results/2026-11-30/` as the frozen historical run. Put new experiments in
a dated result directory and state whether they are exploratory or held out.
Compare policies on the same seed and condition grid. A method that reads object
coordinates, contact flags or target coordinates at inference should be labeled
as privileged, even if its output is a four-value action.

Meta-World's 7 cm success condition checks object-to-target proximity, not a
release, bin placement, or real-robot recovery. Real-robot data requires its own
protocol and evidence; it should never be mixed into the simulation table.
