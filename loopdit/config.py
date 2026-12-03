"""Strict configuration schema, validation, override compilation, and hashing."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REQUIRED_TOP_LEVEL_KEYS = {
    "schema_version",
    "artifact_kind",
    "baseline_profile",
    "upstream",
    "paths",
    "data",
    "model",
    "loop_train",
    "objective",
    "training",
    "inference",
    "metrics",
    "cost",
}

ATOMIC_REPLACE_PATHS = {("model", "topology")}

DENSE_TOPOLOGY_KEYS = {"kind", "depth", "prelude", "core", "coda", "share_core"}
VALID_CACHE_KINDS = {"sampled_latent", "posterior_mean_std", "posterior_mean_logvar", "unresolved"}
VALID_RESIDUAL_SCOPES = {"sublayer", "whole_core"}
VALID_RESIDUAL_RULES = {"constant", "inv_total_rounds"}
VALID_NORMS = {"layernorm", "rmsnorm"}
VALID_FFNS = {"gelu", "swiglu"}
VALID_POS_EMBEDS = {"sincos_2d", "rope_2d"}
VALID_LOOP_COND_KINDS = {"none", "round_sinusoidal", "depth_coordinate"}
VALID_REINJECTION_KINDS = {"none", "add", "gated_add"}
VALID_PREFIX_KINDS = {"none", "prefix_full_target", "depth_trajectory", "intra_loop_self_distill"}
VALID_DENOISING_NORM = {"sum_to_one", "sum"}


class ConfigError(ValueError):
    """Raised when a configuration violates schema or scientific contract rules."""


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"Expected YAML mapping at {path}, got {type(data).__name__}")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def canonical_config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def merge_overrides(
    base: dict[str, Any],
    overrides: dict[str, Any],
    *,
    reject_unknown_keys: bool = True,
    atomic_replace_paths: set[tuple[str, ...]] | None = None,
    _prefix: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Recursively merge overrides into base according to LoopDiT-Lab compile policy.

    - Mappings merge recursively except paths in `atomic_replace_paths` (e.g. `model.topology`),
      which are replaced as a whole object.
    - Lists replace whole lists.
    - Unknown keys raise `ConfigError` when `reject_unknown_keys=True`.
    """
    atomic = ATOMIC_REPLACE_PATHS if atomic_replace_paths is None else atomic_replace_paths
    result = copy.deepcopy(base)
    if not isinstance(overrides, dict):
        raise ConfigError(f"Overrides at {'.'.join(_prefix) or '<root>'} must be a mapping")

    for k, v in overrides.items():
        path = _prefix + (k,)
        if reject_unknown_keys and k not in result:
            raise ConfigError(f"Unknown config key: {'.'.join(path)}")

        if path in atomic:
            if not isinstance(v, dict):
                raise ConfigError(f"Atomic replace path {'.'.join(path)} must be a mapping")
            if reject_unknown_keys and path == ("model", "topology"):
                unknown = set(v.keys()) - DENSE_TOPOLOGY_KEYS
                if unknown:
                    raise ConfigError(f"Unknown topology keys at {'.'.join(path)}: {sorted(unknown)}")
            result[k] = copy.deepcopy(v)
        elif isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = merge_overrides(
                result[k],
                v,
                reject_unknown_keys=reject_unknown_keys,
                atomic_replace_paths=atomic,
                _prefix=path,
            )
        else:
            result[k] = copy.deepcopy(v)
    return result


def compute_physical_blocks(cfg: dict[str, Any]) -> int:
    topo = cfg["model"]["topology"]
    kind = topo.get("kind")
    if kind == "dense":
        depth = topo.get("depth")
        if not isinstance(depth, int) or depth <= 0:
            raise ConfigError(f"Dense topology requires positive int depth, got {depth!r}")
        return depth
    if kind == "sandwich":
        p, c, q = topo.get("prelude"), topo.get("core"), topo.get("coda")
        if not (isinstance(p, int) and p >= 0 and isinstance(c, int) and c > 0 and isinstance(q, int) and q >= 0):
            raise ConfigError(f"Invalid sandwich topology counts: prelude={p}, core={c}, coda={q}")
        return p + c + q
    raise ConfigError(f"Unsupported topology kind: {kind!r}")


def compute_expected_executed_blocks(cfg: dict[str, Any]) -> float:
    topo = cfg["model"]["topology"]
    kind = topo.get("kind")
    if kind == "dense":
        return float(topo["depth"])
    if kind == "sandwich":
        p, c, q = int(topo["prelude"]), int(topo["core"]), int(topo["coda"])
        values = cfg["loop_train"]["values"]
        if not values:
            raise ConfigError("loop_train.values must be non-empty")
        mean_r = sum(float(r) for r in values) / len(values)
        return p + mean_r * c + q
    raise ConfigError(f"Unsupported topology kind: {kind!r}")


def validate_config(
    cfg: dict[str, Any],
    *,
    require_resolved_assets: bool = False,
    require_resolved_metrics: bool = False,
) -> dict[str, Any]:
    """Validate structural, data-protocol, topology, residual, and objective invariants."""
    missing = REQUIRED_TOP_LEVEL_KEYS - set(cfg.keys())
    if missing:
        raise ConfigError(f"Missing top-level config keys: {sorted(missing)}")

    # 1. Data protocol validation
    data = cfg["data"]
    cache_kind = data.get("cache_kind")
    if cache_kind not in VALID_CACHE_KINDS:
        raise ConfigError(f"Invalid data.cache_kind: {cache_kind!r}")

    stored_shape = data.get("stored_shape")
    latent_shape = data.get("latent_shape")
    moments_layout = data.get("moments_layout")

    if require_resolved_assets:
        if not cfg["paths"].get("assets_manifest"):
            raise ConfigError("paths.assets_manifest must be resolved before training/evaluation")
        if cache_kind == "unresolved":
            raise ConfigError("data.cache_kind is unresolved; run scripts/audit_assets.py first")
        if data.get("vae_repo") == "unresolved" or data.get("vae_revision") == "unresolved":
            raise ConfigError("data.vae_repo and data.vae_revision must be resolved")
        if data.get("latent_scale") is None or data.get("cache_is_scaled") is None:
            raise ConfigError("data.latent_scale and data.cache_is_scaled must be explicitly set")

    if stored_shape is not None and latent_shape is not None:
        if cache_kind == "sampled_latent":
            if list(stored_shape) != list(latent_shape):
                raise ConfigError(
                    f"sampled_latent requires stored_shape == latent_shape, got {stored_shape} vs {latent_shape}"
                )
            if moments_layout is not None:
                raise ConfigError("sampled_latent must have moments_layout=null")
        elif cache_kind in {"posterior_mean_std", "posterior_mean_logvar"}:
            expected_ch = int(latent_shape[0]) * 2
            if int(stored_shape[0]) != expected_ch or list(stored_shape[1:]) != list(latent_shape[1:]):
                raise ConfigError(
                    f"{cache_kind} requires stored_shape=[{expected_ch}, ...], got {stored_shape} for latent_shape={latent_shape}"
                )
            if not moments_layout:
                raise ConfigError(f"{cache_kind} requires explicit data.moments_layout")

    # 2. Model dimensions & topology
    model = cfg["model"]
    if model.get("norm", "layernorm") not in VALID_NORMS:
        raise ConfigError(f"Invalid model.norm: {model.get('norm')!r}")
    if model.get("ffn", "gelu") not in VALID_FFNS:
        raise ConfigError(f"Invalid model.ffn: {model.get('ffn')!r}")
    if model.get("pos_embed", "sincos_2d") not in VALID_POS_EMBEDS:
        raise ConfigError(f"Invalid model.pos_embed: {model.get('pos_embed')!r}")
    if int(model["hidden_size"]) != int(model["final_hidden_size"]):
        raise ConfigError(
            f"model.final_hidden_size ({model['final_hidden_size']}) must match model.hidden_size ({model['hidden_size']})"
        )

    topo = model["topology"]
    kind = topo.get("kind")
    loop_train = cfg["loop_train"]
    inference = cfg["inference"]
    train_vals = loop_train.get("values")
    cand_depths = inference.get("candidate_depths")

    if not isinstance(train_vals, list) or not train_vals or any((not isinstance(r, int) or r < 1) for r in train_vals):
        raise ConfigError(f"loop_train.values must be a non-empty list of ints >= 1, got {train_vals!r}")
    if not isinstance(cand_depths, list) or not cand_depths or any((not isinstance(k, int) or k < 1) for k in cand_depths):
        raise ConfigError(f"inference.candidate_depths must be a non-empty list of ints >= 1, got {cand_depths!r}")

    gv = loop_train.get("grad_visits")
    if gv is not None and (not isinstance(gv, int) or gv < 1):
        raise ConfigError(f"loop_train.grad_visits must be null or int >= 1, got {gv!r}")
    lr_scale = float(cfg["training"].get("core_output_lr_scale", 1.0))
    if lr_scale <= 0.0:
        raise ConfigError(f"training.core_output_lr_scale must be > 0, got {lr_scale}")

    if kind == "dense":
        if topo.get("prelude") is not None or topo.get("core") is not None or topo.get("coda") is not None:
            raise ConfigError("Dense topology must not specify prelude/core/coda")
        if topo.get("share_core", False):
            raise ConfigError("Dense topology must have share_core=false")
        if train_vals != [1]:
            raise ConfigError(f"Dense topology only allows loop_train.values=[1], got {train_vals}")
        if cand_depths != [1]:
            raise ConfigError(f"Dense topology only allows inference.candidate_depths=[1], got {cand_depths}")
    elif kind == "sandwich":
        if topo.get("depth") is not None:
            raise ConfigError("Sandwich topology must not specify dense 'depth'")
        compute_physical_blocks(cfg)
    else:
        raise ConfigError(f"Unknown model.topology.kind: {kind!r}")

    # 3. Residual, sharing, condition & state contracts
    res = model["residual"]
    if res.get("scope") not in VALID_RESIDUAL_SCOPES:
        raise ConfigError(f"Invalid model.residual.scope: {res.get('scope')!r}")
    rule = res.get("rule")
    if rule not in VALID_RESIDUAL_RULES:
        raise ConfigError(f"Invalid model.residual.rule: {rule!r}")
    if rule == "constant":
        if res.get("alpha") is None or float(res["alpha"]) <= 0:
            raise ConfigError(f"constant residual rule requires positive alpha, got {res.get('alpha')!r}")
    elif rule == "inv_total_rounds":
        if res.get("alpha") is not None:
            raise ConfigError("inv_total_rounds residual rule must set alpha=null")

    lc_kind = model.get("loop_condition", {}).get("kind", "none")
    if lc_kind not in VALID_LOOP_COND_KINDS:
        raise ConfigError(f"Invalid model.loop_condition.kind: {lc_kind!r}")
    if lc_kind == "depth_coordinate" and cfg["loop_train"].get("depth_grid", "none") == "none":
        raise ConfigError("loop_condition.kind='depth_coordinate' requires loop_train.depth_grid='uniform'")

    reinj = model.get("state", {}).get("input_reinjection", "none")
    if reinj not in VALID_REINJECTION_KINDS:
        raise ConfigError(f"Invalid model.state.input_reinjection: {reinj!r}")

    sharing = model.get("sharing", {})
    if sharing:
        vcap = sharing.get("visit_capacity", 8)
        if not isinstance(vcap, int) or vcap < 1:
            raise ConfigError(f"model.sharing.visit_capacity must be int >= 1, got {vcap!r}")

    # 4. Objective contract
    obj = cfg["objective"]
    if obj.get("prediction") != "velocity" or obj.get("path") != "linear":
        raise ConfigError(
            f"Primary pipeline requires velocity/linear, got {obj.get('prediction')}/{obj.get('path')}"
        )
    if obj.get("time_convention") != "clean_at_0_noise_at_1":
        raise ConfigError(f"Unexpected time_convention: {obj.get('time_convention')!r}")
    if obj.get("denoising_weight_normalization") not in VALID_DENOISING_NORM:
        raise ConfigError(
            f"Invalid denoising_weight_normalization: {obj.get('denoising_weight_normalization')!r}"
        )
    if obj["prefix"].get("kind") not in VALID_PREFIX_KINDS:
        raise ConfigError(f"Unsupported objective.prefix.kind: {obj['prefix'].get('kind')!r}")

    # 5. Metrics strictness
    if require_resolved_metrics:
        m = cfg["metrics"]
        if m.get("reference_stats") in (None, "unresolved") or m.get("evaluator_revision") in (None, "unresolved"):
            raise ConfigError("metrics.reference_stats and metrics.evaluator_revision must be resolved for FID")

    return cfg
