# Grasp Recovery Bench

A reproducible, simulation-only study of what happens after a robot misses a
grasp or drops an object. The central question is whether recovery examples
improve closed-loop behavior without reducing success on undisturbed picks.

The simulator is Meta-World's Sawyer `pick-place-v3`. This is **not** an SO-101
digital twin or a bin-placement task: Meta-World scores proximity to a target
point within 7 cm. No result in this repository is a physical-robot result.

The [50-seed results](RESULTS.md) include both goal success and
simulator-verified regrasp, plus a negative camera-registration stress test.

| Result on 50 assigned seeds | Clean-only BC | Recovery-data BC | Vision + explicit retry |
| --- | ---: | ---: | ---: |
| Undisturbed goal success | 45/50 | 48/50 | 49/50 |
| Missed-grasp strict recovery | 0/50 | 21/50 | 49/50 |
| Dropped-object strict recovery | 0/50 | 34/50 | 49/50 |

Strict recovery means an observed fault, a **new grasp**, and later goal
arrival. Recovery-data BC improved by 42 and 68 percentage points on the two
fault conditions. Its 6-point clean-task difference has a conservative 95%
interval of -31.5 to +42.4 points, so these data do not establish that clean
performance is unaffected. The [interactive results page](https://linxiushen.github.io/grasp-recovery-bench/)
shows all six conditions and the uncut replays; its [source is in `docs/`](docs/).
See the [English](portfolio/CASE_STUDY.en.md)
or [Chinese](portfolio/CASE_STUDY.zh-CN.md) case study for a compact account.

中文概要：项目在仿真中比较正常示教与加入抓空、掉落恢复示教的视觉策略；固定种子、逐回合记录、实际故障核验和置信区间可复现。当前没有购买或测试实体机械臂。

## Methods

The tested policies receive only a fixed 96 x 96 RGB camera image and four
proprioceptive values: end-effector XYZ and gripper openness. Fault scheduling
and scoring can read simulator state; that state never enters either learned
policy at inference. The two teacher policies are explicitly privileged:
Meta-World's upstream scripted teacher and a state-reading recovery teacher
that opens, lifts, realigns, and regrips after an empty close.

The visual candidates have different priors:

| Policy | Training | Runtime behavior |
| --- | --- | --- |
| `bc_clean` | Clean teacher trajectories | Four learned action regressors using engineered RGB/color/geometry features |
| `bc_mixed` | Clean, missed-grasp and drop trajectories | The same model and equal number of training frames as `bc_clean` |
| `vision_controller` | Camera and goal projection calibrated from training images paired with simulator 3D labels | Learned visual localization plus an explicit stateful grasp/retry controller |

The 3D labels are available only during calibration, not at policy inference.
The hybrid controller is not an end-to-end learned policy. The fixed camera,
green object, blue target marker, tabletop height, and controller phases are
engineering assumptions. They make a small CPU experiment feasible, but are
not evidence of general visual grasping.

## Conditions

| Name | Intervention |
| --- | --- |
| `clean` | No fault |
| `missed_grasp` | Move object 6.5 cm at first near-grasp approach; force eight empty-close steps |
| `dropped_object` | Open gripper for twelve steps after a grasp and sufficient lift; hold hand position |
| `missed_grasp_large` | As above, with a 9 cm move; unseen during BC training |
| `dropped_object_late` | Open gripper only above 12 cm; may never trigger if the task finishes first |
| `missed_grasp_fixed` | Move object and force an empty close at step 23 for every policy |

The missed-grasp move is a simulator state intervention, not a modeled external
push. Drop uses gripper actuation and physics. An intervention command and an
observed physical fault are recorded separately. `action` is the teacher or
policy request; `applied_action` is the simulator action after forced overrides;
`fault_override` marks affected steps. BC training excludes those steps.

## Evaluation

Every policy gets the same seeds and assigned conditions. Fault onset in the
approach-gated conditions depends on the policy's progress; the fixed-step
condition checks that selection effect. Reports retain both the success rate
over all assigned episodes and the conditional rate among verified physical
faults. The main recovery metric requires a recorded new grasp **and** later
arrival near the target. Meta-World goal success alone is reported separately.

Per-condition reports include event exposure, time to regrasp and goal,
clean-task regression, paired wins/losses, Wilson intervals for rates, an exact
paired sign test, and a conservative 95% interval for paired success
differences. Intervals describe variation over simulator seeds with one fixed
training run. Multiple condition comparisons are exploratory; p-values are
unadjusted.

The BC study uses seeds 0-119, with a fixed hash split into 96 training and
24 offline validation seeds. Visual calibration fits reset-frame marker/3D
correspondences from these 120 training seeds.
Development used 700-711, 800-803, 900-919, and
950-951, plus small smoke cases. Final test seeds are 10000-10049 and were
held untouched until both visual approaches were frozen.

## Install

Tested on macOS 26.6.2, Apple M5, CPython 3.12.14, Meta-World 3.0.0 and
MuJoCo 3.3.7. The setup needs no robot or paid cloud service.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m sim_recovery.smoke_simulator
.venv/bin/python -m unittest discover -s tests -v
```

Run the following commands from this repository directory after installation.
They regenerate the training data and models; the released, frozen models are
also available in `results/2026-11-30/`:

```bash
.venv/bin/python -m sim_recovery.episodes \
  --out artifacts/train-0-119 --seeds 0:120 \
  --conditions clean missed_grasp dropped_object

.venv/bin/python -m sim_recovery.train \
  --data artifacts/train-0-119 --out artifacts/bc_clean.pkl \
  --mode clean --iterations 75 --frame-budget 5103

.venv/bin/python -m sim_recovery.train \
  --data artifacts/train-0-119 --out artifacts/bc_mixed.pkl \
  --mode mixed --iterations 75 --frame-budget 5103

.venv/bin/python -m sim_recovery.train_perception \
  --seeds 0:120 --eval-seeds 800:804 --out artifacts/vision_calibration.npz

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sim_recovery.benchmark \
  --baseline artifacts/bc_clean.pkl --candidate artifacts/bc_mixed.pkl \
  --seeds 10000:10050 \
  --development-seeds 0:123,700:712,800:804,900:920,950:952 \
  --out artifacts/bc-final --capture-seeds 10000

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sim_recovery.robustness \
  --model artifacts/vision_calibration.npz \
  --seeds 11000:11020 --shift-x 4 --out artifacts/camera-shift4
```

The published test contains three policy comparisons on the same 50 seeds.
To reproduce every comparison from the released checkpoints, run these commands
with three **new** output directories. They also save the trace pairs needed
to rebuild both published videos:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sim_recovery.benchmark \
  --baseline results/2026-11-30/bc_clean.pkl \
  --candidate results/2026-11-30/bc_mixed.pkl \
  --seeds 10000:10050 --capture-seeds 10003 \
  --development-seeds 0:123,700:712,800:804,900:920,950:952 \
  --out artifacts/repro-clean-vs-mixed

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sim_recovery.benchmark \
  --baseline results/2026-11-30/bc_mixed.pkl \
  --candidate results/2026-11-30/vision_calibration_v2.npz \
  --seeds 10000:10050 --capture-seeds 10000 \
  --development-seeds 0:123,700:712,800:804,900:920,950:952 \
  --out artifacts/repro-mixed-vs-vision

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m sim_recovery.benchmark \
  --baseline recovery_teacher \
  --candidate results/2026-11-30/vision_calibration_v2.npz \
  --seeds 10000:10050 \
  --development-seeds 0:123,700:712,800:804,900:920,950:952 \
  --out artifacts/repro-teacher-vs-vision

.venv/bin/python -m sim_recovery.video \
  --left artifacts/repro-clean-vs-mixed/traces/missed_grasp_10003_bc_clean.npz \
  --right artifacts/repro-clean-vs-mixed/traces/missed_grasp_10003_bc_mixed.npz \
  --out artifacts/repro-clean-vs-mixed.mp4

.venv/bin/python -m sim_recovery.video \
  --left artifacts/repro-mixed-vs-vision/traces/missed_grasp_10000_bc_mixed.npz \
  --right artifacts/repro-mixed-vs-vision/traces/missed_grasp_10000_vision_controller.npz \
  --out artifacts/repro-mixed-vs-vision.mp4
```

`benchmark.py` refuses evaluation seeds found in model training/validation or
the explicitly declared development set. Each run writes `config.json` with
model and source hashes, `episodes.jsonl`, `report.json`, and optional trace
NPZs. `merge.py` checks hashes and completeness when results are run in
parallel shards. `video.py` renders two saved traces side by side as an uncut
MP4.

For LeRobot policy evaluation, see the experimental
[EnvHub adapter](integrations/lerobot_envhub/README.md). It exposes the Sawyer
simulation as condition suites and has a local Gymnasium contract smoke check;
the released BC models are not LeRobot checkpoints and have not been evaluated
with `lerobot-eval`.

## Limits

- The target is a free-space marker. Goal proximity is not physical placement
  into a box or a verified release.
- Training and test layouts share one fixed camera, marked object, target
  appearance, simulator and physics settings. There is no lighting, texture,
  camera-mount or real-world domain-shift evaluation in the headline results.
- One scheduled fault occurs at most once per episode; the benchmark does not
  test repeated failures, multi-object clutter or safety constraints.
- The direct-action BC model is a CPU-friendly baseline with engineered visual
  features. It is not a pretrained VLA or a diffusion policy.
- Real SO-101 control, camera calibration, gripper contact, latency and bin
  placement remain untested. Hardware purchase is paused.

Code is MIT licensed. Meta-World, MuJoCo and other dependencies retain their
own licenses. [Contributions](CONTRIBUTING.md) that add falsifiable robustness
checks, independent policies or clearer evaluation are welcome.
