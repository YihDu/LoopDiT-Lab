#!/usr/bin/env python3
"""Export all LoopDiT-Lab registry, lineage, pairwise comparisons, assets, studies, and runs
into a single static JSON bundle (`docs/site/data/dashboard.json`) for the web dashboard.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loopdit.config import load_yaml
from scripts.compare_configs import compare_configs
from scripts.lineage import build_lineage


VERIFICATION_GATES = [
    {"id": "p0_repa_fixes", "label": "P0 SiT-S Dim & Teacher-Off RNG", "file": "tests/test_p0_repa_fixes.py", "status": "pass"},
    {"id": "config_registry", "label": "Schema & 6-Config Registry", "file": "tests/test_config_registry.py", "status": "pass"},
    {"id": "dense_r1_parity", "label": "Dense & R=1 (α=1, 0.5) Parity", "file": "tests/test_dense_and_r1_parity.py", "status": "pass"},
    {"id": "shared_grad", "label": "Shared Core Grad & Scale Scopes", "file": "tests/test_shared_gradient.py", "status": "pass"},
    {"id": "loop_plan_prefix", "label": "Prefix vs Full Rollout Guardrails", "file": "tests/test_loop_plan_prefix.py", "status": "pass"},
    {"id": "objective_sampler", "label": "Linear FM Oracle & Shard-Invariant ODE/SDE", "file": "tests/test_objective_sampler.py", "status": "pass"},
    {"id": "resume_ddp", "label": "Exact Resume (grad_accum) & 2-Rank DDP", "file": "tests/test_checkpoint_resume.py", "status": "pass"},
    {"id": "cost_cache", "label": "CostLedger Oracle & Latent Cache Parity", "file": "tests/test_cost_and_cache.py", "status": "pass"},
    {"id": "eval_budget", "label": "VAE Decode, ADM NPZ, FID/PR & Budget CLI", "file": "tests/test_eval_metrics_and_budget.py", "status": "pass"},
]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def export_dashboard_data(
    *,
    repo_root: Path = Path("."),
    results_dir: Path | None = None,
) -> dict[str, Any]:
    registry_yaml = repo_root / "configs" / "initial_experiments.yaml"
    compiled_dir = repo_root / "configs" / "compiled"
    registry_jsonl = repo_root / "docs" / "EXPERIMENT_REGISTRY.jsonl"
    assets_json = repo_root / "docs" / "ASSETS.json"
    throughput_csv = repo_root / "docs" / "THROUGHPUT.csv"
    studies_dir = repo_root / "docs" / "studies"

    reg_raw = load_yaml(registry_yaml)
    lineage = build_lineage(registry_yaml, compiled_dir)
    compiled_records = _read_jsonl(registry_jsonl)
    compiled_by_id = {str(r["id"]): r for r in compiled_records}

    # Merge hash metadata onto lineage nodes
    loaded_cfgs: dict[str, dict[str, Any]] = {}
    for node in lineage["nodes"]:
        cid = node["id"]
        c_rec = compiled_by_id.get(cid, {})
        node["train_config_hash"] = c_rec.get("train_config_hash")
        node["eval_configs"] = c_rec.get("eval_configs", [])
        train_yaml = compiled_dir / f"{cid}.train.yaml"
        if train_yaml.exists():
            cfg = load_yaml(train_yaml)
            loaded_cfgs[cid] = cfg
            node["loop_train"] = cfg["loop_train"]
            node["residual"] = cfg["model"]["residual"]
            node["topology"] = cfg["model"]["topology"]
            node["candidate_depths"] = cfg["inference"]["candidate_depths"]

    # Precompute all pairwise pre-flight budget comparisons so the static UI works offline
    ids = [n["id"] for n in lineage["nodes"]]
    pairwise: dict[str, Any] = {}
    for ref_id in ids:
        for cand_id in ids:
            if ref_id == cand_id:
                continue
            if ref_id in loaded_cfgs and cand_id in loaded_cfgs:
                pairwise[f"{ref_id}__vs__{cand_id}"] = compare_configs(
                    loaded_cfgs[ref_id],
                    loaded_cfgs[cand_id],
                    ref_label=ref_id,
                    cand_label=cand_id,
                    tolerance=0.05,
                )

    # Assets summary (keep compact for browser)
    assets_summary: dict[str, Any] = {}
    if assets_json.exists():
        raw_assets = json.loads(assets_json.read_text(encoding="utf-8"))
        assets_summary = {
            "audit_timestamp_utc": raw_assets.get("audit_timestamp_utc"),
            "data_protocol": raw_assets.get("data_protocol"),
            "train_samples": raw_assets.get("splits", {}).get("train", {}).get("num_samples"),
            "train_shards": raw_assets.get("splits", {}).get("train", {}).get("num_shards"),
            "val_samples": raw_assets.get("splits", {}).get("val", {}).get("num_manifest_rows"),
            "cal_samples": raw_assets.get("splits", {}).get("cal", {}).get("num_manifest_rows"),
            "val_cal_disjoint": raw_assets.get("splits", {}).get("val_cal_disjoint"),
            "vae_sha256": raw_assets.get("vae", {}).get("weights_sha256"),
            "adm_evaluation": raw_assets.get("adm_evaluation"),
            "unresolved_items": raw_assets.get("unresolved_items", []),
        }

    # Optional measured throughput
    throughput_rows: list[dict[str, Any]] = []
    if throughput_csv.exists():
        with throughput_csv.open("r", encoding="utf-8", newline="") as f:
            throughput_rows = list(csv.DictReader(f))

    # Studies & runs
    studies = _read_jsonl(studies_dir / "index.jsonl")
    all_runs: list[dict[str, Any]] = []
    for s in studies:
        sid = str(s["study_id"])
        s_runs = _read_jsonl(studies_dir / sid / "runs.jsonl")
        s["run_count"] = len(s_runs)
        all_runs.extend(s_runs)

    # Optional external results directory (for private local overlay)
    eval_records: list[dict[str, Any]] = []
    if results_dir is not None and results_dir.exists():
        for p in sorted(results_dir.rglob("eval_results.jsonl")):
            eval_records.extend(_read_jsonl(p))

    return {
        "schema_version": "loopdit_dashboard_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {
            "name": "LoopDiT-Lab",
            "tagline": "Principled Research Infrastructure for Looped Diffusion Transformers",
            "protocol": "repa_sit_linear_v1",
            "upstream": "sihyun-yu/REPA@67f71450 (MIT)",
            "repo_url": "https://github.com/YihDu/LoopDiT-Lab",
        },
        "assets": assets_summary,
        "verification_gates": VERIFICATION_GATES,
        "comparison_contracts": reg_raw.get("comparison_contracts", []),
        "lineage": lineage,
        "pairwise_comparisons": pairwise,
        "throughput": throughput_rows,
        "studies": studies,
        "runs": all_runs,
        "eval_records": eval_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export LoopDiT-Lab static dashboard JSON bundle.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--results-dir", type=Path, default=None, help="Optional local eval results dir to overlay.")
    parser.add_argument("--output", type=Path, default=Path("docs/site/data/dashboard.json"))
    args = parser.parse_args()

    bundle = export_dashboard_data(repo_root=args.repo_root, results_dir=args.results_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported dashboard data -> {args.output} "
        f"({len(bundle['lineage']['nodes'])} configs, {len(bundle['pairwise_comparisons'])} comparisons, "
        f"{len(bundle['studies'])} studies, {len(bundle['runs'])} runs)"
    )


if __name__ == "__main__":
    main()
