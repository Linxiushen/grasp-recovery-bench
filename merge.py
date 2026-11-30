"""Merge frozen benchmark shards and rescore a selected pair of policies."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sim_recovery.evaluation import summarize_paired


def merge(inputs: list[Path], out: Path, baseline: str, candidate: str) -> dict:
    if not inputs or len(inputs) != len(set(inputs)):
        raise ValueError("provide unique benchmark directories")
    configs = []
    all_rows = []
    source_files = {}
    for directory in inputs:
        config_path = directory / "config.json"
        episodes_path = directory / "episodes.jsonl"
        report_path = directory / "report.json"
        if not all(path.exists() for path in (config_path, episodes_path, report_path)):
            raise ValueError(f"incomplete benchmark directory: {directory}")
        config = json.loads(config_path.read_text())
        original = json.loads(report_path.read_text())
        if not original["complete"]:
            raise ValueError(f"source benchmark was incomplete: {directory}")
        configs.append(config)
        all_rows.extend(json.loads(line) for line in episodes_path.read_text().splitlines() if line)
        source_files[str(directory)] = hashlib.sha256(episodes_path.read_bytes()).hexdigest()
    reference = configs[0]
    for config in configs[1:]:
        for key in ("conditions", "size", "horizon", "split", "source_sha256", "metaworld", "mujoco"):
            if config[key] != reference[key]:
                raise ValueError(f"benchmark shards disagree on {key}")
    model_hashes = {}
    for config in configs:
        for path, digest in config["model_sha256"].items():
            if path in model_hashes and model_hashes[path] != digest:
                raise ValueError(f"model changed between shards: {path}")
            model_hashes[path] = digest
    seeds = sorted({seed for config in configs for seed in config["seeds"]})
    development = {seed for config in configs for seed in config["development_seeds"]}
    report = summarize_paired(
        all_rows, baseline=baseline, candidate=candidate,
        expected_seeds=seeds, expected_conditions=reference["conditions"],
        split=reference["split"], development_seeds=development,
    )
    if not report["complete"]:
        raise ValueError(f"merged benchmark is incomplete: {report['diagnostics'][:10]}")
    out.mkdir(parents=True, exist_ok=False)
    merged_config = {
        "baseline": baseline, "candidate": candidate, "seeds": seeds,
        "conditions": reference["conditions"], "size": reference["size"],
        "horizon": reference["horizon"], "split": reference["split"],
        "development_seeds": sorted(development),
        "source_sha256": reference["source_sha256"],
        "merge_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "score_source_sha256": hashlib.sha256(
            (Path(__file__).parent / "evaluation.py").read_bytes()).hexdigest(),
        "input_episode_sha256": source_files,
        "model_sha256": model_hashes,
        "metaworld": reference["metaworld"], "mujoco": reference["mujoco"],
    }
    (out / "config.json").write_text(json.dumps(merged_config, indent=2) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (out / "episodes.jsonl").write_text("".join(
        json.dumps(row, allow_nan=False) + "\n" for row in all_rows
        if row["policy"] in (baseline, candidate) and row["split"] == reference["split"]
    ))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = merge(args.inputs, args.out, args.baseline, args.candidate)
    print(json.dumps({condition: group["paired_success_difference"]
                      for condition, group in report["conditions"].items()}, indent=2))


if __name__ == "__main__":
    main()
