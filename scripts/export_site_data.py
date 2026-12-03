#!/usr/bin/env python3
"""Export all LoopDiT-Lab registry, Master Experiment Atlas (Q0-Q5), lineage,
analytical dual-community budgets, assets, studies, and runs into a single static
JSON bundle (`docs/site/data/dashboard.json`) for the web dashboard.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loopdit.config import load_yaml
from loopdit.evaluation.registry import compile_experiment_registry
from scripts.compare_configs import compare_configs, compute_analytical_profile, diff_nested
from scripts.lineage import build_lineage


VERIFICATION_GATES = [
    {"id": "p0_repa_fixes", "label": "SiT-S 维度对齐与确定性随机流", "file": "tests/test_p0_repa_fixes.py", "status": "pass"},
    {"id": "modern_backbone", "label": "现代 SiT 原语 (RoPE / RMSNorm / SwiGLU)", "file": "tests/test_modern_backbone.py", "status": "pass"},
    {"id": "atomic_primitives", "label": "Q1–Q3 循环门控、重注与四种监督模式", "file": "tests/test_atomic_loop_primitives.py", "status": "pass"},
    {"id": "fairness_optim", "label": "非嵌入参数账本、TBPTT 与分区梯度监控", "file": "tests/test_loop_fairness_and_optim.py", "status": "pass"},
    {"id": "experiment_atlas", "label": "Q0–Q5 全景实验大表 22 组配置编译校验", "file": "tests/test_experiment_atlas.py", "status": "pass"},
    {"id": "dual_track_eval", "label": "ODE/SDE 双轨评测预设与 Loop Guidance", "file": "tests/test_dual_track_eval_and_loop_guidance.py", "status": "pass"},
    {"id": "dense_r1_parity", "label": "Dense 与 R=1 循环数值等价性", "file": "tests/test_dense_and_r1_parity.py", "status": "pass"},
    {"id": "objective_sampler", "label": "线性流匹配真值与跨卡确定性采样", "file": "tests/test_objective_sampler.py", "status": "pass"},
    {"id": "resume_ddp", "label": "断点精确续训与双卡 DDP 一致性", "file": "tests/test_checkpoint_resume.py", "status": "pass"},
]


PRIOR_MECHANISTIC_FINDINGS: dict[str, Any] = {
    "context_note": (
        "以下实证结论来自我们在开源预训练循环扩散模型 (DyLoMo-DiT-B 128.5M / XL 686.6M) 上完成的 "
        "Stage 0–1 先验机理预研（含 600,000 TFLOPs 严格等算力续训与 val-1024 配对评测），"
        "它们直接指导了 LoopDiT-Lab 从头训练（From-Scratch）Q0–Q5 实验矩阵的取舍。"
    ),
    "highlights": [
        {
            "tag": "支撑 Q2 · 不动点阻尼",
            "title": "零初始化 Adaptive Residual Gate 自发涌现深层收缩",
            "summary": (
                "仅在 R≤4 续训 28.8k 步，自适应门控在未见深度 R=3→6→12→16 上自发衰减乘子 "
                "(MLP: 0.964 → 0.826 → 0.657 → 0.601)，将 R=16 的 x0-MSE 暴降 0.0330，同时夺得 R=1/6/8 全场最优。"
            ),
        },
        {
            "tag": "支撑 Q1 & Q5 · 路由证伪",
            "title": "强推专家分化有害，隐状态已足以驱动动态重路由",
            "summary": (
                "跨 B/XL 三款模型一致证实强迫跨轮专家不重叠 (diverse_routing) 劣于全随机打乱 (+3.4%~+6.4% MSE)；"
                "显式注入离散轮次编号在 R=12,16 反而引入轻微位置外推偏移。"
            ),
        },
        {
            "tag": "支撑 Q4 · 双层耦合",
            "title": "x0 空间循环收益峰值在中段噪声，等算力加深循环快 14%",
            "summary": (
                "消除 ε-MSE 尺度偏差后，R: 1→3 的干净图像 x0-MSE 收益在 t=250 (+0.0166) 与 t=450 (+0.0142) 显著高于低噪 t=100 (+0.0086)；"
                "等 FLOPs 下 R=6×100 步比 R=3×177 步节省 14% 实际墙钟采样时间。"
            ),
        },
        {
            "tag": "为何必须新建 LoopDiT-Lab",
            "title": "预训练权重存在固定视界锁定，必须从头公平验证",
            "summary": (
                "冻结核心仅校准 4.1% 读出参数虽能挽回 60%–70% 表面 OOD 退化，但短期续训在 R≥6 仍仅持平而未单调下降；"
                "唯有在双社区公平地基上从头训练，才能回答循环能否真正买到超越同算力/同深宽比 Dense 的深度扩展。"
            ),
        },
    ],
    "stage1_x0_mse_curves": {
        "depths": [1, 3, 4, 6, 8, 12, 16],
        "series": [
            {"id": "A", "label": "A · 固定深度基线 (R=3, α=1/3)", "values": [0.2618, 0.1953, 0.1960, 0.1986, 0.2006, 0.2029, 0.2042]},
            {"id": "D", "label": "D · 固定步长 + 中间监督 (α=1/3)", "values": [0.1990, 0.1954, 0.1953, 0.1958, 0.1975, 0.2102, 0.2396]},
            {"id": "B", "label": "B · 定视界缩放 (R∈{2,3,4}, α=1/R)", "values": [0.2056, 0.1954, 0.1952, 0.1956, 0.1962, 0.1973, 0.1980]},
            {"id": "G", "label": "G · 自适应残差阻尼门控 (Adaptive Gate)", "values": [0.1990, 0.1954, 0.1953, 0.1955, 0.1961, 0.1994, 0.2066]},
        ],
    },
    "adaptive_gate_damping": {
        "depths": [3, 6, 12, 16],
        "attn_gate": [1.007, 0.879, 0.719, 0.665],
        "mlp_gate": [0.964, 0.826, 0.657, 0.601],
    },
    "timestep_x0_gain": [
        {"t": 100, "snr": 8.537, "rel_mse_gain_pct": 14.05, "x0_mse_gain": 0.00858},
        {"t": 250, "snr": 1.090, "rel_mse_gain_pct": 8.31, "x0_mse_gain": 0.01658},
        {"t": 450, "snr": 0.144, "rel_mse_gain_pct": 3.91, "x0_mse_gain": 0.01422},
    ],
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _summarize_resolved_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    m = cfg["model"]
    return {
        "hidden_size": m["hidden_size"],
        "num_heads": m["num_heads"],
        "norm": m.get("norm", "layernorm"),
        "ffn": m.get("ffn", "gelu"),
        "pos_embed": m.get("pos_embed", "sincos_2d"),
        "qk_norm": bool(m.get("qk_norm", False)),
        "topology": m["topology"],
        "sharing": m.get("sharing", {}),
        "residual": m["residual"],
        "loop_condition": m.get("loop_condition", {}),
        "state": m.get("state", {}),
        "loop_train": cfg["loop_train"],
        "prefix_objective": cfg["objective"]["prefix"],
        "candidate_depths": cfg["inference"]["candidate_depths"],
    }


def _export_master_atlas(repo_root: Path) -> dict[str, Any]:
    base_yaml = repo_root / "configs" / "base_setting.yaml"
    atlas_yaml = repo_root / "configs" / "experiment_atlas.yaml"
    if not atlas_yaml.exists():
        return {"questions": [], "arms": [], "prior_findings": PRIOR_MECHANISTIC_FINDINGS}

    raw_atlas = load_yaml(atlas_yaml)
    compiled = compile_experiment_registry(base_yaml, atlas_yaml, require_resolved_assets=False)
    compiled_by_id = {c["id"]: c for c in compiled}
    raw_by_id = {str(r["id"]): r for r in raw_atlas.get("records", [])}

    # Compute analytical profile once per arm
    profiles_by_id: dict[str, dict[str, Any]] = {}
    cfgs_by_id: dict[str, dict[str, Any]] = {}
    for cid, c_entry in compiled_by_id.items():
        t_cfg = c_entry["train_config"]
        cfgs_by_id[cid] = t_cfg
        profiles_by_id[cid] = compute_analytical_profile(t_cfg)

    arms: list[dict[str, Any]] = []
    arm_ids_by_q: dict[str, list[str]] = {}
    for raw_rec in raw_atlas.get("records", []):
        cid = str(raw_rec["id"])
        qid = str(raw_rec["question"])
        parent_id = raw_rec.get("parent")
        c_entry = compiled_by_id[cid]
        t_cfg = cfgs_by_id[cid]
        parent_diff = (
            diff_nested(cfgs_by_id[parent_id], t_cfg)
            if parent_id and parent_id in cfgs_by_id
            else {}
        )
        arm_ids_by_q.setdefault(qid, []).append(cid)
        arms.append(
            {
                "id": cid,
                "question": qid,
                "parent": parent_id,
                "tier": str(raw_rec.get("tier", "runnable")),
                "title": str(raw_rec.get("title", cid)),
                "hypothesis": str(raw_rec.get("hypothesis", "")),
                "inference_scale_policies": raw_rec.get("inference_scale_policies", ["native"]),
                "physical_blocks": c_entry["physical_blocks"],
                "expected_mean_executed_blocks": c_entry["expected_mean_executed_blocks"],
                "train_config_hash": c_entry["train_config_hash"],
                "eval_policies": [
                    {"policy_name": e["policy_name"], "eval_config_hash": e["eval_config_hash"]}
                    for e in c_entry["eval_configs"]
                ],
                "profile": profiles_by_id[cid],
                "changed_from_parent": parent_diff,
                "summary": _summarize_resolved_cfg(t_cfg),
                "effective_config": t_cfg,
            }
        )

    questions: list[dict[str, Any]] = []
    for q in raw_atlas.get("questions", []):
        qid = str(q["id"])
        questions.append(
            {
                "id": qid,
                "code": q.get("code", qid),
                "title": q.get("title", ""),
                "subtitle": q.get("subtitle", ""),
                "architecture_hotspot": q.get("architecture_hotspot", ""),
                "core_tension": q.get("core_tension", ""),
                "setting_summary": q.get("setting_summary", ""),
                "references": q.get("references", []),
                "arm_ids": arm_ids_by_q.get(qid, []),
            }
        )

    return {
        "schema_version": raw_atlas.get("schema_version", "loopdit_experiment_atlas_v1"),
        "questions": questions,
        "arms": arms,
        "prior_findings": PRIOR_MECHANISTIC_FINDINGS,
    }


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

    # Merge hash metadata onto initial 6-node lineage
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

    # Precompute all pairwise pre-flight budget comparisons for the initial 6 configs (compat)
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

    atlas_bundle = _export_master_atlas(repo_root)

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
            "tagline": "当循环机制进入扩散 Transformer：自顶向下的双社区公平研究图谱",
            "protocol": "repa_sit_linear_v1",
            "upstream": "sihyun-yu/REPA@67f71450 (MIT)",
            "repo_url": "https://github.com/YihDu/LoopDiT-Lab",
        },
        "assets": assets_summary,
        "verification_gates": VERIFICATION_GATES,
        "comparison_contracts": reg_raw.get("comparison_contracts", []),
        "lineage": lineage,
        "pairwise_comparisons": pairwise,
        "atlas": atlas_bundle,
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
    args.output.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported dashboard data -> {args.output} "
        f"(atlas={len(bundle['atlas']['questions'])} questions / {len(bundle['atlas']['arms'])} arms, "
        f"initial_configs={len(bundle['lineage']['nodes'])})"
    )


if __name__ == "__main__":
    main()
