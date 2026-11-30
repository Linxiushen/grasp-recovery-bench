# Frozen Simulation Results

The policies and condition grid were frozen before test seeds 10000-10049.
`bc_clean.pkl`, `bc_mixed.pkl` and `vision_calibration_v2.npz` are the tested
checkpoints. Pickle files must only be loaded from a trusted source.

The three report directories retain `config.json`, `episodes.jsonl`, and
`report.json`. Each config contains model, source and input-log SHA-256 values.
The `input_episode_sha256` entries refer to the original local shards, which
are not published. The merged per-episode logs, models, source hashes and
reports are public; the top-level README has commands for rerunning each
comparison from the released checkpoints.
The `robustness-shift4` directory contains the separate 20-seed camera-shift
test. Videos are uncut side-by-side rollouts selected for illustration.

The full 120-seed training RGB archive is omitted to keep the repository
small. Recreate it with the commands in the top-level README and the pinned
software versions. The local `artifacts/` directory retains original shards,
per-seed traces, training logs and partial interrupted performance runs.
