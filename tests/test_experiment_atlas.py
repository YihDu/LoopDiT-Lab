"""CPU tests for the top-down Q0-Q5 Master Experiment Atlas and BASE-TALL-D12 shape baseline."""
from __future__ import annotations

from pathlib import Path

from loopdit.config import load_yaml
from loopdit.evaluation.registry import compile_experiment_registry
from scripts.compare_configs import compare_configs

ROOT = Path(__file__).resolve().parents[1]


def test_master_experiment_atlas_compiles_cleanly() -> None:
    atlas_raw = load_yaml(ROOT / "configs/experiment_atlas.yaml")
    q_ids = [q["id"] for q in atlas_raw["questions"]]
    assert q_ids == ["Q0", "Q1", "Q2", "Q3", "Q4", "Q5"]

    records = compile_experiment_registry(
        ROOT / "configs/base_setting.yaml",
        ROOT / "configs/experiment_atlas.yaml",
        require_resolved_assets=False,
    )
    assert len(records) >= 20
    # Every record references a declared top-down question
    rec_by_id = {r["id"]: r for r in atlas_raw["records"]}
    for r in records:
        assert rec_by_id[r["id"]]["question"] in set(q_ids)


def test_base_tall_d12_matches_loop_s2_non_embedding_params_and_depth() -> None:
    records = compile_experiment_registry(
        ROOT / "configs/base_setting.yaml",
        ROOT / "configs/experiment_atlas.yaml",
        require_resolved_assets=False,
    )
    by_id = {r["id"]: r["train_config"] for r in records}
    tall = by_id["BASE-TALL-D12"]
    s2 = by_id["LOOP-S2"]

    cmp = compare_configs(s2, tall, ref_label="LOOP-S2", cand_label="BASE-TALL-D12", tolerance=0.05)
    # BASE-TALL-D12 has 12 sequential blocks AND matches LOOP-S2 non-embedding params within ±5%
    assert cmp["candidate"]["physical_blocks"] == 12
    assert cmp["reference"]["mean_executed_blocks"] == 12.0
    assert "unique_non_embedding_params" in cmp["matched_budgets"]
