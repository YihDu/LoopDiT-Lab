#!/usr/bin/env python3
"""Compile configs/base_setting.yaml + configs/initial_experiments.yaml into validated YAMLs & EXPERIMENT_REGISTRY.jsonl."""
from __future__ import annotations

import argparse
from pathlib import Path

from loopdit.evaluation.registry import compile_experiment_registry, write_compiled_registry


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile LoopDiT-Lab experiment registry.")
    parser.add_argument("--base", type=Path, default=Path("configs/base_setting.yaml"))
    parser.add_argument("--registry", type=Path, default=Path("configs/initial_experiments.yaml"))
    parser.add_argument("--compiled-dir", type=Path, default=Path("configs/compiled"))
    parser.add_argument("--out-jsonl", type=Path, default=Path("docs/EXPERIMENT_REGISTRY.jsonl"))
    parser.add_argument("--require-resolved-assets", action="store_true")
    args = parser.parse_args()

    records = compile_experiment_registry(
        args.base,
        args.registry,
        require_resolved_assets=args.require_resolved_assets,
    )
    jsonl_path = write_compiled_registry(
        records,
        compiled_dir=args.compiled_dir,
        registry_jsonl_path=args.out_jsonl,
    )
    print(f"Compiled {len(records)} records -> {jsonl_path}")
    for r in records:
        pols = [e["policy_name"] for e in r["eval_configs"]]
        print(
            f"  {r['id']:10s} phys={r['physical_blocks']:2d} exec={r['expected_mean_executed_blocks']:4.1f} "
            f"train_hash={r['train_config_hash']} eval_policies={pols}"
        )


if __name__ == "__main__":
    main()
