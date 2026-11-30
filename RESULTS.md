# Results: 2026-11-30

This is a simulation-only evaluation on 50 previously unused Meta-World
initialization seeds (10000-10049). Each of four frozen policies ran six
conditions, for 1,200 complete episodes. The per-episode logs, model/source
hashes and score reports are in `results/2026-11-30/`. Ten independent
shards each passed the 120-record completeness check before merging.

## Goal Success

These counts use **all 50 assigned episodes per condition**. Meta-World calls
an episode successful when the object comes within 7 cm of its target. It does
not require a new grasp after a fault.

| Condition | BC clean | BC with recovery | Visual localization + controller | Privileged recovery teacher |
| --- | ---: | ---: | ---: | ---: |
| No fault | 45/50 | 48/50 | 49/50 | 50/50 |
| Missed grasp, 6.5 cm | 1/50 | 22/50 | 49/50 | 50/50 |
| Missed grasp, 9 cm | 1/50 | 12/50 | 49/50 | 50/50 |
| Missed grasp, fixed step 23 | 2/50 | 14/50 | 50/50 | 50/50 |
| Object dropped after lift | 8/50 | 43/50 | 49/50 | 49/50 |
| Object dropped later/higher | 25/50 | 30/50 | 48/50 | 41/50 |

The two BC models had the same architecture, 5,103 controllable training
frames and 75 boosting iterations. Their 96/24 train/validation seed split
was identical. The mixed model used clean, missed-grasp and dropped-object
recovery examples; the clean model used only clean examples. The visual
localization controller instead fitted camera/goal projection from 120
training images and used explicit grasp/retry phases. Its scores are a
different method comparison, not an isolated effect of more training data.

## Verified Recovery

A stricter recovery requires an observed physical fault, a later new grasp,
and subsequent arrival near the target. The table shows `joint successes /
physically faulted episodes`; exposure differs by policy for approach-gated
faults. Untriggered episodes remain in the 50-episode denominator of the
paired differences below.

| Condition | BC clean | BC with recovery | Visual localization + controller | Privileged recovery teacher |
| --- | ---: | ---: | ---: | ---: |
| Missed grasp, 6.5 cm | 0/49 | 21/49 | 49/49 | 45/50 |
| Missed grasp, 9 cm | 0/49 | 11/49 | 49/49 | 45/50 |
| Missed grasp, fixed step 23 | 0/50 | 12/50 | 50/50 | 44/50 |
| Object dropped after lift | 0/41 | 34/42 | 49/49 | 39/42 |
| Object dropped later/higher | 0/20 | 4/23 | 43/44 | 14/23 |

Among all 50 assigned seeds, adding recovery demonstrations improved strict
recovery over the clean-only BC model by **42 percentage points** for ordinary
misses (21 versus 0) and **68 points** for ordinary drops (34 versus 0).
The paired conservative 95% intervals are respectively **+4.3 to +71.8**
and **+34.1 to +89.2** percentage points. These intervals cover seed
variation for a fixed model and simulator, not variation across training
runs or real hardware. Five perturbation comparisons are exploratory;
reported sign-test p-values have no multiple-comparison adjustment.

The fixed-step miss deliberately applies the intervention at the same time
for all policies, reducing the fault-trigger selection issue. Under that
condition BC recovery achieved 12/50 strict recoveries versus 0/50 for
clean BC, while the visual controller achieved 50/50. For the later/higher
drop, only 20, 23, 44 and 23 of 50 episodes respectively experienced a
physical drop, so the 50-episode goal-success counts alone are not recovery
rates. A teacher can also move an object near the goal without a recorded
new grasp, which explains why its goal-success count can exceed its strict
recovery count.

## Camera Registration Stress

The frozen visual controller was tested on 20 more untouched seeds
(11000-11019). The simulator and control code were unchanged; only the
96 x 96 image passed to the controller was shifted four pixels to the right
with a black fill at the left edge.

| Condition | Original image: goal success | Shifted image: goal success |
| --- | ---: | ---: |
| No fault | 20/20 | 1/20 |
| Missed grasp | 20/20 | 0/20 |
| Dropped object | 20/20 | 0/20 |

The shifted policy reached the physical-fault trigger in only 3/20 missed
grasp and 1/20 drop episodes. This is mainly a failure to control under
camera misregistration, not a measured conditional recovery rate. Camera
recalibration and appearance variation are prerequisites for hardware claims.

## Evidence And Limits

- [BC comparison](results/2026-11-30/bc-clean-vs-mixed/report.json)
- [BC versus visual controller](results/2026-11-30/bc-mixed-vs-vision/report.json)
- [Privileged teacher versus visual controller](results/2026-11-30/teacher-vs-vision/report.json)
- [Camera-shift stress](results/2026-11-30/robustness-shift4/report.json)
- [Uncut clean-BC versus recovery-BC missed-grasp replay](results/2026-11-30/demo_clean_vs_mixed_missed_10003.mp4)
- [Uncut recovery-BC versus visual-controller replay](results/2026-11-30/demo_bc_vs_vision_missed_10000.mp4)

The illustrative seed 10003 replay was selected after scoring; its twelve
replayed episode records exactly match the original final-test records.
Video selection did not affect the 50-seed results. An initial evaluation
attempt was interrupted only to limit OpenMP thread oversubscription; seven
overlapping completed records matched the single-thread rerun exactly.
Those partial logs were excluded from every final report.

The project uses one fixed camera, conspicuous color markers, one object,
one fault at most per episode and a simplified Sawyer task. The 6.5/9 cm
miss uses an object-position intervention; the drop uses gripper actuation
and physical fall. There is no bin, verified release, real SO-101 result,
lighting randomization, or sim-to-real guarantee.
