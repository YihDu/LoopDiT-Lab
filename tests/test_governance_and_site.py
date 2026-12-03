"""CPU tests for governance guard, pre-flight comparator, lineage tree, and static dashboard exporter."""
from __future__ import annotations

from pathlib import Path

from loopdit.config import load_yaml
from scripts.compare_configs import compare_configs
from scripts.export_site_data import export_dashboard_data
from scripts.guard import check_paths
from scripts.lineage import build_lineage, format_lineage_tree


def test_guard_blocks_protected_and_scratch_names() -> None:
    assert check_paths(["loopdit/models/looped_sit.py", "tests/test_x.py"]) == []
    v1 = check_paths(["samplers.py"])
    assert len(v1) == 1 and "Protected path" in v1[0]
    assert check_paths(["samplers.py"], allow_protected=True) == []
    v2 = check_paths(["docs/TODO.md"])
    assert len(v2) == 1 and "Forbidden scratch" in v2[0]


def test_preflight_budget_comparator_iso_compute_and_iso_param() -> None:
    d12 = load_yaml(Path("configs/compiled/BASE-D12.train.yaml"))
    d8 = load_yaml(Path("configs/compiled/BASE-D8.train.yaml"))
    s2 = load_yaml(Path("configs/compiled/LOOP-S2.train.yaml"))

    cmp_compute = compare_configs(d12, s2, ref_label="BASE-D12", cand_label="LOOP-S2")
    assert "train_flops_per_update" in cmp_compute["matched_budgets"]
    assert "gen_flops_per_sample" in cmp_compute["matched_budgets"]
    assert "unique_params" in cmp_compute["different_budgets"]
    assert "model.residual.alpha" in cmp_compute["effective_config_diff"]

    cmp_param = compare_configs(d8, s2, ref_label="BASE-D8", cand_label="LOOP-S2")
    assert "unique_params" in cmp_param["matched_budgets"]
    assert "train_flops_per_update" in cmp_param["different_budgets"]


def test_lineage_tree_and_dashboard_export() -> None:
    lineage = build_lineage()
    assert lineage["roots"] == ["BASE-D12"]
    assert len(lineage["nodes"]) == 6
    tree_txt = format_lineage_tree(lineage)
    assert "BASE-D12" in tree_txt
    assert "LOOP-S2" in tree_txt
    assert "LOOP-VR" in tree_txt

    bundle = export_dashboard_data()
    assert bundle["schema_version"] == "loopdit_dashboard_v1"
    assert len(bundle["lineage"]["nodes"]) == 6
    assert len(bundle["pairwise_comparisons"]) == 30
    assert len(bundle["atlas"]["questions"]) == 6
    assert len(bundle["atlas"]["arms"]) == 25
    assert len(bundle["studies"]) >= 1
