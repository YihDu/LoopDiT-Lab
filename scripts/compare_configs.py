#!/usr/bin/env python3
"""Pre-flight CPU budget comparison and effective config diff for LoopDiT-Lab.

Inspired by LoopTitan's pre-train budget contract, adapted to Diffusion Transformers:
  - unique_params
  - train_flops_per_update (3x forward * global_batch_size, expected over loop_train.values)
  - gen_flops_per_sample (at representative K, NFE=num_steps, CFG branches)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from loopdit.config import canonical_config_hash, load_yaml, validate_config
from loopdit.models.looped_sit import build_model_from_config
from loopdit.training.budget import estimate_sit_forward_flops


def diff_nested(left: Any, right: Any, prefix: str = "") -> dict[str, dict[str, Any]]:
    """Return effective key-level differences between two resolved configs."""
    out: dict[str, dict[str, Any]] = {}
    if isinstance(left, dict) and isinstance(right, dict):
        for k in sorted(set(left.keys()) | set(right.keys())):
            sub = f"{prefix}.{k}" if prefix else str(k)
            out.update(diff_nested(left.get(k), right.get(k), sub))
    elif left != right:
        out[prefix] = {"reference": left, "candidate": right}
    return out


def compute_analytical_profile(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute analytical params, train FLOPs/update, and gen FLOPs/sample on CPU."""
    model = build_model_from_config(cfg)
    unique_params = int(sum(p.numel() for p in model.parameters()))

    loop_values = [int(v) for v in cfg["loop_train"]["values"]]
    mean_r = float(sum(loop_values)) / float(len(loop_values))
    global_bs = int(cfg["training"]["global_batch_size"])

    # Expected training forward FLOPs per sample across loop_train.values
    fwd_per_r: list[float] = []
    for r_val in loop_values:
        info = estimate_sit_forward_flops(
            batch_size=1,
            num_tokens=model.x_embedder.num_patches,
            hidden_size=model.hidden_size,
            mlp_ratio=model.mlp_ratio,
            in_channels=model.in_channels,
            patch_size=model.patch_size,
            out_channels=model.out_channels,
            prelude_blocks=model.prelude_depth,
            core_blocks=model.core_depth * (r_val if model.topology_kind == "sandwich" else 0),
            coda_blocks=model.coda_depth,
            readout_calls=1,
        )
        fwd_per_r.append(float(info["total_forward_flops"]))
    mean_fwd_per_sample = sum(fwd_per_r) / len(fwd_per_r)
    train_flops_per_update = 3.0 * mean_fwd_per_sample * global_bs

    # Representative generation FLOPs per sample at native K (round(mean_r) for sandwich, 1 for dense)
    rep_k = 1 if model.topology_kind == "dense" else int(round(mean_r))
    inf = cfg["inference"]
    num_steps = int(inf["num_steps"])
    sampler = str(inf["sampler"])
    cfg_scale = float(inf["cfg_scale"])
    g_lo, g_hi = float(inf["guidance_interval"][0]), float(inf["guidance_interval"][1])
    # Branches per denoiser step: 2 when CFG > 1 inside guidance interval, else 1
    cfg_active_frac = max(0.0, min(1.0, g_hi - g_lo)) if cfg_scale > 1.0 else 0.0
    branches_per_call = 1.0 + cfg_active_frac
    calls_per_step = 2.0 if sampler == "heun_ode" else 1.0
    total_branches = num_steps * calls_per_step * branches_per_call

    gen_fwd_info = estimate_sit_forward_flops(
        batch_size=1,
        num_tokens=model.x_embedder.num_patches,
        hidden_size=model.hidden_size,
        mlp_ratio=model.mlp_ratio,
        in_channels=model.in_channels,
        patch_size=model.patch_size,
        out_channels=model.out_channels,
        prelude_blocks=model.prelude_depth,
        core_blocks=model.core_depth * (rep_k if model.topology_kind == "sandwich" else 0),
        coda_blocks=model.coda_depth,
        readout_calls=1,
    )
    gen_flops_per_sample = float(gen_fwd_info["total_forward_flops"]) * total_branches

    phys_blocks = model.prelude_depth + model.core_depth + model.coda_depth
    mean_exec_blocks = (
        model.prelude_depth + model.core_depth * mean_r + model.coda_depth
        if model.topology_kind == "sandwich"
        else float(phys_blocks)
    )
    return {
        "config_hash": canonical_config_hash(cfg),
        "topology": model.topology_kind,
        "physical_blocks": phys_blocks,
        "mean_executed_blocks": round(mean_exec_blocks, 3),
        "unique_params": unique_params,
        "train_flops_per_update": train_flops_per_update,
        "gen_flops_per_sample": gen_flops_per_sample,
        "rep_eval_K": rep_k,
        "eval_num_steps": num_steps,
        "eval_cfg_scale": cfg_scale,
    }


def compare_configs(
    ref_cfg: dict[str, Any],
    cand_cfg: dict[str, Any],
    *,
    ref_label: str = "reference",
    cand_label: str = "candidate",
    tolerance: float = 0.05,
) -> dict[str, Any]:
    if not math.isfinite(tolerance) or not (0.0 <= tolerance < 1.0):
        raise ValueError(f"tolerance must be in [0, 1), got {tolerance}")
    validate_config(ref_cfg, require_resolved_assets=False)
    validate_config(cand_cfg, require_resolved_assets=False)

    ref_prof = compute_analytical_profile(ref_cfg)
    cand_prof = compute_analytical_profile(cand_cfg)

    budget_keys = ("unique_params", "train_flops_per_update", "gen_flops_per_sample")
    matched: dict[str, dict[str, Any]] = {}
    different: dict[str, dict[str, Any]] = {}
    for key in budget_keys:
        lv = float(ref_prof[key])
        rv = float(cand_prof[key])
        rel = (rv - lv) / lv if lv != 0.0 else (0.0 if rv == 0.0 else float("inf"))
        entry = {
            "reference": ref_prof[key],
            "candidate": cand_prof[key],
            "rel_diff": round(rel, 6),
            "within_tolerance": abs(rel) <= tolerance,
        }
        if abs(rel) <= tolerance:
            matched[key] = entry
        else:
            different[key] = entry

    effective_diff = diff_nested(ref_cfg, cand_cfg)
    return {
        "reference_label": ref_label,
        "candidate_label": cand_label,
        "tolerance": tolerance,
        "reference": ref_prof,
        "candidate": cand_prof,
        "matched_budgets": matched,
        "different_budgets": different,
        "unknown_until_run": ["measured_throughput", "val_denoising_mse", "fid", "sfid", "precision", "recall"],
        "effective_config_diff": effective_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight CPU budget comparator for two LoopDiT-Lab YAML configs.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--json", action="store_true", help="Emit raw JSON only.")
    args = parser.parse_args()

    res = compare_configs(
        load_yaml(args.reference),
        load_yaml(args.candidate),
        ref_label=args.reference.stem,
        cand_label=args.candidate.stem,
        tolerance=args.tolerance,
    )
    if args.json:
        print(json.dumps(res, indent=2))
        return

    print(f"Comparison: {res['reference_label']} vs {res['candidate_label']} (tol=±{args.tolerance * 100:.1f}%)")
    for section_name, section in (("MATCHED", res["matched_budgets"]), ("DIFFERENT", res["different_budgets"])):
        for k, v in section.items():
            pct = v["rel_diff"] * 100.0
            print(f"  [{section_name:9s}] {k:24s} ref={v['reference']:,.3g}  cand={v['candidate']:,.3g}  ({pct:+.2f}%)")
    print(f"Effective config diff ({len(res['effective_config_diff'])} fields):")
    for k, v in res["effective_config_diff"].items():
        print(f"  - {k}: {v['reference']!r} -> {v['candidate']!r}")


if __name__ == "__main__":
    main()
