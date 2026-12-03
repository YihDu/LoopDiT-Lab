#!/usr/bin/env python3
"""Aggregate eval_results.jsonl files into a single paper-ready TSV/JSONL summary."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


COLUMNS = [
    "checkpoint_sha",
    "checkpoint_step",
    "training_seed",
    "eval_seed",
    "data_protocol",
    "prediction_type",
    "K",
    "scale_rule",
    "sampler",
    "num_steps",
    "cfg_scale",
    "denoiser_calls",
    "block_calls_per_sample",
    "estimated_gen_flops_per_sample",
    "measured_latency_sec_per_sample",
    "fid",
    "precision",
    "recall",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate LoopDiT-Lab evaluation JSONL files.")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for p in args.inputs:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                m = rec.get("metrics") or {}
                flat = {c: rec.get(c) for c in COLUMNS if c not in {"fid", "precision", "recall"}}
                flat["fid"] = m.get("fid")
                flat["precision"] = m.get("precision")
                flat["recall"] = m.get("recall")
                rows.append(flat)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(COLUMNS)]
    for r in rows:
        lines.append("\t".join("" if r.get(c) is None else str(r.get(c)) for c in COLUMNS))
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
