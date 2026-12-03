"""Tests for config schema, unknown-key rejection, atomic topology replacement, and registry compilation."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from loopdit.config import ConfigError, load_yaml, merge_overrides, validate_config
from loopdit.evaluation.registry import compile_experiment_registry

ROOT = Path(__file__).resolve().parents[1]


def test_unknown_key_rejected():
    base = load_yaml(ROOT / "configs/base_setting.yaml")
    with pytest.raises(ConfigError, match="Unknown config key"):
        merge_overrides(base, {"model": {"nonexistent_flag": True}}, reject_unknown_keys=True)


def test_dense_rejects_k_greater_than_1():
    base = load_yaml(ROOT / "configs/base_setting.yaml")
    bad = copy.deepcopy(base)
    bad["inference"]["candidate_depths"] = [1, 2]
    with pytest.raises(ConfigError, match="Dense topology only allows"):
        validate_config(bad)


def test_moments_shape_mismatch_rejected():
    base = load_yaml(ROOT / "configs/base_setting.yaml")
    bad = copy.deepcopy(base)
    bad["data"]["cache_kind"] = "posterior_mean_std"
    bad["data"]["stored_shape"] = [4, 32, 32]
    bad["data"]["moments_layout"] = "channel_concat_mean_std"
    with pytest.raises(ConfigError, match="posterior_mean_std requires stored_shape"):
        validate_config(bad)


def test_initial_six_configs_compile_with_distinct_eval_hashes():
    recs = compile_experiment_registry(
        ROOT / "configs/base_setting.yaml",
        ROOT / "configs/initial_experiments.yaml",
        require_resolved_assets=False,
    )
    ids = [r["id"] for r in recs]
    assert ids == ["BASE-D12", "BASE-D8", "LOOP-U2", "LOOP-S2", "LOOP-VR", "LOOP-VH"]

    by_id = {r["id"]: r for r in recs}
    assert by_id["BASE-D12"]["physical_blocks"] == 12
    assert by_id["BASE-D8"]["physical_blocks"] == 8
    assert by_id["LOOP-S2"]["physical_blocks"] == 8
    assert by_id["LOOP-S2"]["expected_mean_executed_blocks"] == 12.0

    # LOOP-S2 has two distinct eval policies with distinct hashes without duplicating training.
    s2_evals = {e["policy_name"]: e["eval_config_hash"] for e in by_id["LOOP-S2"]["eval_configs"]}
    assert set(s2_evals.keys()) == {"fixed_0p5", "inv_total_rounds"}
    assert s2_evals["fixed_0p5"] != s2_evals["inv_total_rounds"]
