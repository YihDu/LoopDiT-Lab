#!/usr/bin/env python3
"""Pre-flight CPU budget comparison and effective config diff for LoopDiT-Lab.

Enforces dual-community fairness standards (LoopTitan + SiT/REPA):
  - unique_non_embedding_params (excludes PatchEmbed, Timestep/Label embedders, and FinalLayer)
  - unique_params (full model owner parameters)
  - train_flops_per_update (accounts for sampled-depth expectation, p50/p95 quantiles, prefix readouts & grad_visits)
  - gen_flops_per_sample (at representative K, NFE=num_steps, CFG branches)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from loopdit.config import canonical_config_hash, load_yaml, validate_config
from loopdit.models.looped_sit import LoopedSiT, build_model_from_config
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


def count_model_parameters(model: LoopedSiT) -> dict[str, int]:
    embed_and_head_ids: set[int] = set()
    for mod in (model.x_embedder, model.t_embedder, model.y_embedder, model.final_layer):
        for p in mod.parameters():
            embed_and_head_ids.add(id(p))

    total = 0
    non_embed = 0
    seen: set[int] = set()
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        total += n
        if id(p) not in embed_and_head_ids:
            non_embed += n
    return {
        "unique_params": int(total),
        "unique_non_embedding_params": int(non_embed),
        "embedding_and_head_params": int(total - non_embed),
    }


def _single_round_update_flops(
    model: LoopedSiT,
    cfg: dict[str, Any],
    r_val: int,
) -> float:
    global_bs = int(cfg["training"]["global_batch_size"])
    prefix_kind = str(cfg["objective"]["prefix"]["kind"])
    prefix_weight = float(cfg["objective"]["prefix"]["weight"])
    grad_visits = cfg["loop_train"].get("grad_visits")

    extra_prefix_readouts = 0
    if prefix_kind != "none" and prefix_weight > 0.0 and r_val > 1:
        extra_prefix_readouts += (r_val - 1)
        if prefix_kind == "depth_trajectory":
            extra_prefix_readouts += 1
    total_readouts = 1 + extra_prefix_readouts

    fwd = estimate_sit_forward_flops(
        batch_size=1,
        num_tokens=model.x_embedder.num_patches,
        hidden_size=model.hidden_size,
        mlp_ratio=model.mlp_ratio,
        in_channels=model.in_channels,
        patch_size=model.patch_size,
        out_channels=model.out_channels,
        prelude_blocks=model.prelude_depth,
        core_blocks=model.core_depth * (r_val if model.topology_kind == "sandwich" else 0),
        coda_blocks=model.coda_depth * total_readouts,
        readout_calls=total_readouts,
    )
    if grad_visits is None or model.topology_kind == "dense" or int(grad_visits) >= r_val:
        bwd_flops = 2.0 * float(fwd["total_forward_flops"])
    else:
        # Truncated BPTT: backward covers coda + final_layer + last min(r_val, grad_visits) core visits
        g_vis = min(r_val, int(grad_visits))
        bwd_sub = estimate_sit_forward_flops(
            batch_size=1,
            num_tokens=model.x_embedder.num_patches,
            hidden_size=model.hidden_size,
            mlp_ratio=model.mlp_ratio,
            in_channels=model.in_channels,
            patch_size=model.patch_size,
            out_channels=model.out_channels,
            prelude_blocks=0,
            core_blocks=model.core_depth * g_vis,
            coda_blocks=model.coda_depth * total_readouts,
            readout_calls=total_readouts,
        )
        bwd_flops = 2.0 * float(bwd_sub["total_forward_flops"])

    return (float(fwd["total_forward_flops"]) + bwd_flops) * global_bs


def compute_analytical_profile(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute analytical total/non-embed params, train FLOPs (mean + p50/p95), and gen FLOPs/sample on CPU."""
    model = build_model_from_config(cfg)
    p_counts = count_model_parameters(model)

    loop_values = sorted(int(v) for v in cfg["loop_train"]["values"])
    mean_r = float(sum(loop_values)) / float(len(loop_values))

    per_r_update = [_single_round_update_flops(model, cfg, r_val) for r_val in loop_values]
    train_flops_per_update = sum(per_r_update) / len(per_r_update)
    p50_idx = int(0.50 * (len(per_r_update) - 1))
    p95_idx = int(math.ceil(0.95 * len(per_r_update)) - 1)
    p50_train_flops = per_r_update[max(0, p50_idx)]
    p95_train_flops = per_r_update[max(0, min(len(per_r_update) - 1, p95_idx))]

    rep_k = 1 if model.topology_kind == "dense" else int(round(mean_r))
    inf = cfg["inference"]
    num_steps = int(inf["num_steps"])
    sampler = str(inf["sampler"])
    cfg_scale = float(inf["cfg_scale"])
    g_lo, g_hi = float(inf["guidance_interval"][0]), float(inf["guidance_interval"][1])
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
        **p_counts,
        "train_flops_per_update": train_flops_per_update,
        "train_flops_p50": p50_train_flops,
        "train_flops_p95": p95_train_flops,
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

    budget_keys = (
        "unique_non_embedding_params",
        "unique_params",
        "train_flops_per_update",
        "gen_flops_per_sample",
    )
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
            print(f"  [{section_name:9s}] {k:28s} ref={v['reference']:,.3g}  cand={v['candidate']:,.3g}  ({pct:+.2f}%)")
    print(f"Effective config diff ({len(res['effective_config_diff'])} fields):")
    for k, v in res["effective_config_diff"].items():
        print(f"  - {k}: {v['reference']!r} -> {v['candidate']!r}")


if __name__ == "__main__":
    main()
