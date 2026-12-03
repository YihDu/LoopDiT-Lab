#!/usr/bin/env python3
"""Estimate training GPU-hours vs. generation/evaluation GPU-hours from measured THROUGHPUT.csv.

Strictly separates:
  - training_gpu_hours (for a target step count or target training TFLOPs budget)
  - eval_gpu_hours_exploratory (e.g., 5,000 samples across candidate depths & eval policies)
  - eval_gpu_hours_confirmatory (e.g., 50,000 samples across selected checkpoints)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_throughput_csv(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def load_registry_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[str(rec["id"])] = rec
    return out


def estimate_budgets(
    throughput_rows: list[dict[str, Any]],
    registry: dict[str, dict[str, Any]],
    *,
    train_steps: int = 100_000,
    num_eval_checkpoints: int = 4,
    exploratory_samples: int = 5_000,
    confirmatory_samples: int = 50_000,
    eval_seeds: int = 2,
) -> list[dict[str, Any]]:
    estimates: list[dict[str, Any]] = []
    for row in throughput_rows:
        cid = str(row["config_id"])
        world_size = int(row["world_size"])
        sec_per_step = float(row["train_sec_per_step"])
        tflops_per_update = float(row["train_est_tflops_per_update"])
        gen_sec_per_sample = float(row["gen_sec_per_sample"])
        eval_k_ref = max(1, int(row["eval_K"]))

        train_gpu_hours = (train_steps * sec_per_step * world_size) / 3600.0
        total_train_pflops = (train_steps * tflops_per_update) / 1e3

        rec = registry.get(cid, {})
        eval_configs = rec.get("eval_configs") or [{"policy_name": "native", "candidate_depths": [eval_k_ref]}]
        # Scale generation latency linearly with executed blocks relative to benchmarked eval_K
        num_policies = len(eval_configs)
        candidate_depths = eval_configs[0].get("candidate_depths") or [eval_k_ref]
        depth_multiplier = sum(float(k) / float(eval_k_ref) for k in candidate_depths)

        # Exploratory: all checkpoints × all eval policies × all candidate depths × eval_seeds
        exploratory_eval_gpu_hours = (
            num_eval_checkpoints * num_policies * depth_multiplier * eval_seeds * exploratory_samples * gen_sec_per_sample
        ) / 3600.0

        # Confirmatory: final checkpoint × primary policy × native K (1x) × 1 seed (50K)
        confirmatory_eval_gpu_hours = (confirmatory_samples * gen_sec_per_sample) / 3600.0

        estimates.append(
            {
                "config_id": cid,
                "device_name": row.get("device_name", ""),
                "world_size": world_size,
                "train_steps": train_steps,
                "total_train_pflops": round(total_train_pflops, 3),
                "train_gpu_hours": round(train_gpu_hours, 3),
                "num_eval_policies": num_policies,
                "candidate_depths": candidate_depths,
                "exploratory_eval_gpu_hours": round(exploratory_eval_gpu_hours, 3),
                "confirmatory_eval_gpu_hours": round(confirmatory_eval_gpu_hours, 3),
                "total_gpu_hours": round(train_gpu_hours + exploratory_eval_gpu_hours + confirmatory_eval_gpu_hours, 3),
            }
        )
    return estimates


def render_markdown_table(estimates: list[dict[str, Any]]) -> str:
    header = (
        "| Config | Train Steps | Est. Train PFLOPs | Train GPU-h | Exploratory Eval GPU-h | Confirmatory Eval GPU-h | Total GPU-h |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    lines = [header]
    tot_tr = tot_ex = tot_cf = 0.0
    for e in estimates:
        tot_tr += e["train_gpu_hours"]
        tot_ex += e["exploratory_eval_gpu_hours"]
        tot_cf += e["confirmatory_eval_gpu_hours"]
        lines.append(
            f"| `{e['config_id']}` | {e['train_steps']:,} | {e['total_train_pflops']:.2f} | "
            f"{e['train_gpu_hours']:.2f} | {e['exploratory_eval_gpu_hours']:.2f} | "
            f"{e['confirmatory_eval_gpu_hours']:.2f} | {e['total_gpu_hours']:.2f} |"
        )
    lines.append(
        f"| **Total** | — | — | **{tot_tr:.2f}** | **{tot_ex:.2f}** | **{tot_cf:.2f}** | **{tot_tr + tot_ex + tot_cf:.2f}** |"
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate training vs. evaluation GPU-hours from THROUGHPUT.csv.")
    parser.add_argument("--throughput-csv", type=Path, default=Path("docs/THROUGHPUT.csv"))
    parser.add_argument("--registry-jsonl", type=Path, default=Path("docs/EXPERIMENT_REGISTRY.jsonl"))
    parser.add_argument("--train-steps", type=int, default=100_000)
    parser.add_argument("--num-eval-checkpoints", type=int, default=4)
    parser.add_argument("--exploratory-samples", type=int, default=5_000)
    parser.add_argument("--confirmatory-samples", type=int, default=50_000)
    parser.add_argument("--eval-seeds", type=int, default=2)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    rows = load_throughput_csv(args.throughput_csv)
    reg = load_registry_jsonl(args.registry_jsonl) if args.registry_jsonl.exists() else {}
    est = estimate_budgets(
        rows,
        reg,
        train_steps=args.train_steps,
        num_eval_checkpoints=args.num_eval_checkpoints,
        exploratory_samples=args.exploratory_samples,
        confirmatory_samples=args.confirmatory_samples,
        eval_seeds=args.eval_seeds,
    )
    md = render_markdown_table(est)
    print(md)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(est, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
