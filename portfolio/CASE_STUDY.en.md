# Recovering After a Missed Grasp: A Reproducible Simulation Study

**Focus:** Embodied AI evaluation and robot-learning engineering. See the [repository overview](../README.md) and [full results](../RESULTS.md) for code, checkpoints, episode logs, and videos. This project runs only in Meta-World Sawyer `pick-place-v3`; it has no physical-robot results.

## Question and design

Success on an undisturbed pick says little about what a robot does after it misses or drops an object. I built a closed-loop evaluation with clean picks, two missed-grasp distances, a fixed-step miss, and two drop conditions. Four policies each ran all six conditions on the same 50 previously unused seeds: 1,200 completed episodes. The scorer separates a commanded intervention from an observed physical fault. **Strict recovery** requires an observed fault, a subsequent new grasp, and later arrival near the target.

The controlled comparison uses two visual behavior-cloning (BC) policies with the same architecture, 5,103 controllable training frames, and 75 boosting iterations. One learns only clean demonstrations; the other includes missed-grasp and drop-recovery demonstrations. At inference, they receive a fixed 96 x 96 RGB view, end-effector XYZ, and gripper openness. A visual-localization plus explicit retry controller and a simulator-state-reading teacher provide method comparisons. Their performance cannot be attributed to additional BC training examples.

## Findings

| Metric (all 50 assigned seeds) | Clean BC | Recovery BC | Visual + explicit controller |
| --- | ---: | ---: | ---: |
| Clean-task goal success | 45/50 | 48/50 | 49/50 |
| Strict recovery after an ordinary miss | 0/50 | 21/50 | 49/50 |
| Strict recovery after an ordinary drop | 0/50 | 34/50 | 49/50 |
| Strict recovery after a fixed-step miss | 0/50 | 12/50 | 50/50 |

Recovery demonstrations improved the BC policy's strict recovery by 42 percentage points after ordinary misses and 68 points after ordinary drops, while clean-task goal success changed from 45/50 to 48/50. The fixed-step intervention checks whether approach-dependent fault exposure affects the comparison. The explicit controller's high score comes with strong priors: a fixed camera, conspicuous color markers, and hand-designed control phases. It is not an end-to-end learning result.

A negative stress test was decisive: shifting only the controller's input image four pixels right reduced clean-task goal success from 20/20 to 1/20 on 20 additional unused seeds. Camera registration is therefore a major obstacle before any hardware-transfer claim.

## Evidence and limits

The repository includes frozen test seeds, model and source hashes, per-episode records, score reports, and an [uncut side-by-side replay](../results/2026-11-30/demo_clean_vs_mixed_missed_10003.mp4). The full training-image archive is omitted for size but can be regenerated with the pinned dependencies and README commands.

Meta-World scores proximity within 7 cm of a target point, **not bin placement or verified release**. The study has one object, one fixed camera, and at most one fault per episode. It does not validate an SO-101, real gripper contact, latency, lighting variation, or sim-to-real transfer. Camera recalibration and appearance variation should precede a separate physical-robot acceptance test.
