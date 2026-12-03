"""Experiment registry compiler: compiles base_setting + initial_experiments into validated configs & eval policies."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loopdit.config import (
    ConfigError,
    canonical_config_hash,
    compute_expected_executed_blocks,
    compute_physical_blocks,
    load_yaml,
    merge_overrides,
    save_yaml,
    validate_config,
)


def compile_experiment_registry(
    base_config_path: str | Path,
    registry_path: str | Path,
    *,
    require_resolved_assets: bool = False,
) -> list[dict[str, Any]]:
    """Compile every record's `overrides` onto base_setting.yaml and derive independent eval configs.

    - Only `record['overrides']` is merged into the training config.
    - `inference_scale_policies` is treated strictly as evaluation-queue metadata: each policy
      produces a separate validated evaluation config with its own `eval_config_hash` without
      duplicating training runs.
    """
    base_cfg = load_yaml(base_config_path)
    reg = load_yaml(registry_path)

    policy = reg.get("compile_policy", {})
    reject_unknown = bool(policy.get("reject_unknown_keys", True))
    atomic_paths = {
        tuple(p.split(".")) for p in policy.get("atomic_replace_paths", ["model.topology"])
    }
    eval_policy_overrides = reg.get("evaluation_policy_overrides", {})

    compiled_records: list[dict[str, Any]] = []
    for rec in reg.get("records", []):
        rec_id = str(rec["id"])
        overrides = rec.get("overrides", {})
        train_cfg = merge_overrides(
            base_cfg,
            overrides,
            reject_unknown_keys=reject_unknown,
            atomic_replace_paths=atomic_paths,
        )
        validate_config(train_cfg, require_resolved_assets=require_resolved_assets)

        phys = compute_physical_blocks(train_cfg)
        exec_mean = compute_expected_executed_blocks(train_cfg)
        if policy.get("validate_derived_counts", True):
            if "physical_blocks" in rec and int(rec["physical_blocks"]) != phys:
                raise ConfigError(
                    f"{rec_id}: physical_blocks mismatch: registry={rec['physical_blocks']} vs computed={phys}"
                )
            if "expected_mean_executed_blocks" in rec and abs(float(rec["expected_mean_executed_blocks"]) - exec_mean) > 1e-6:
                raise ConfigError(
                    f"{rec_id}: expected_mean_executed_blocks mismatch: "
                    f"registry={rec['expected_mean_executed_blocks']} vs computed={exec_mean}"
                )

        train_hash = canonical_config_hash(train_cfg)

        eval_configs: list[dict[str, Any]] = []
        scale_policies = rec.get("inference_scale_policies")
        if scale_policies:
            for pol_name in scale_policies:
                if pol_name not in eval_policy_overrides:
                    raise ConfigError(f"{rec_id}: unknown inference_scale_policy {pol_name!r}")
                eval_cfg = merge_overrides(
                    train_cfg,
                    eval_policy_overrides[pol_name],
                    reject_unknown_keys=reject_unknown,
                    atomic_replace_paths=atomic_paths,
                )
                validate_config(eval_cfg, require_resolved_assets=require_resolved_assets)
                eval_configs.append(
                    {
                        "policy_name": pol_name,
                        "eval_config_hash": canonical_config_hash(eval_cfg),
                        "config": eval_cfg,
                    }
                )
        else:
            eval_configs.append(
                {
                    "policy_name": "native",
                    "eval_config_hash": train_hash,
                    "config": train_cfg,
                }
            )

        compiled_records.append(
            {
                "id": rec_id,
                "purpose": rec.get("purpose"),
                "note": rec.get("note"),
                "physical_blocks": phys,
                "expected_mean_executed_blocks": exec_mean,
                "train_config_hash": train_hash,
                "train_config": train_cfg,
                "eval_configs": eval_configs,
            }
        )

    return compiled_records


def write_compiled_registry(
    compiled_records: list[dict[str, Any]],
    *,
    compiled_dir: str | Path,
    registry_jsonl_path: str | Path,
) -> Path:
    out_dir = Path(compiled_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(registry_jsonl_path)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for entry in compiled_records:
        rec_id = entry["id"]
        train_yaml = out_dir / f"{rec_id}.train.yaml"
        save_yaml(entry["train_config"], train_yaml)

        eval_entries = []
        for ev in entry["eval_configs"]:
            pol = ev["policy_name"]
            ev_yaml = out_dir / f"{rec_id}.eval.{pol}.yaml"
            save_yaml(ev["config"], ev_yaml)
            eval_entries.append(
                {
                    "policy_name": pol,
                    "eval_config_hash": ev["eval_config_hash"],
                    "config_path": str(ev_yaml),
                }
            )

        summary = {
            "id": rec_id,
            "purpose": entry["purpose"],
            "physical_blocks": entry["physical_blocks"],
            "expected_mean_executed_blocks": entry["expected_mean_executed_blocks"],
            "train_config_hash": entry["train_config_hash"],
            "train_config_path": str(train_yaml),
            "eval_configs": eval_entries,
        }
        lines.append(json.dumps(summary, ensure_ascii=True))

    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return jsonl_path
