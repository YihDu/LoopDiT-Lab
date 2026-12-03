#!/usr/bin/env python3
"""Print and export the experiment lineage tree for LoopDiT-Lab."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from loopdit.config import load_yaml
from scripts.compare_configs import compute_analytical_profile, diff_nested


def build_lineage(
    registry_yaml: Path = Path("configs/initial_experiments.yaml"),
    compiled_dir: Path = Path("configs/compiled"),
) -> dict[str, Any]:
    reg = load_yaml(registry_yaml)
    records = reg.get("records") or []
    nodes: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    for rec in records:
        cid = str(rec["id"])
        order.append(cid)
        train_yaml = compiled_dir / f"{cid}.train.yaml"
        cfg = load_yaml(train_yaml) if train_yaml.exists() else {}
        profile = compute_analytical_profile(cfg) if cfg else {}
        nodes[cid] = {
            "id": cid,
            "parent": rec.get("parent"),
            "purpose": rec.get("purpose", ""),
            "physical_blocks": rec.get("physical_blocks"),
            "expected_mean_executed_blocks": rec.get("expected_mean_executed_blocks"),
            "inference_scale_policies": rec.get("inference_scale_policies", ["native"]),
            "note": rec.get("note", ""),
            "profile": profile,
            "changed_from_parent": {},
            "children": [],
            "_cfg": cfg,
        }

    roots: list[str] = []
    for cid in order:
        parent = nodes[cid]["parent"]
        if parent and parent in nodes:
            nodes[parent]["children"].append(cid)
            if nodes[parent]["_cfg"] and nodes[cid]["_cfg"]:
                nodes[cid]["changed_from_parent"] = diff_nested(nodes[parent]["_cfg"], nodes[cid]["_cfg"])
        else:
            roots.append(cid)

    clean_nodes = []
    for cid in order:
        n = dict(nodes[cid])
        n.pop("_cfg", None)
        clean_nodes.append(n)
    return {"roots": roots, "nodes": clean_nodes}


def format_lineage_tree(lineage: dict[str, Any]) -> str:
    by_id = {n["id"]: n for n in lineage["nodes"]}
    lines: list[str] = []

    def _walk(cid: str, prefix: str, is_last: bool, is_root: bool) -> None:
        n = by_id[cid]
        prof = n.get("profile") or {}
        params_m = prof.get("unique_params", 0) / 1e6
        exec_b = prof.get("mean_executed_blocks", n.get("expected_mean_executed_blocks"))
        changed_keys = list((n.get("changed_from_parent") or {}).keys())
        delta_str = f" Δ[{', '.join(changed_keys[:4])}{'…' if len(changed_keys) > 4 else ''}]" if changed_keys else ""
        branch = "" if is_root else ("└── " if is_last else "├── ")
        lines.append(
            f"{prefix}{branch}{cid} ({n['purpose']} | {params_m:.2f}M params | exec={exec_b} blk){delta_str}"
        )
        next_prefix = prefix + ("" if is_root else ("    " if is_last else "│   "))
        children = n.get("children") or []
        for idx, ch in enumerate(children):
            _walk(ch, next_prefix, idx == len(children) - 1, False)

    for idx, r in enumerate(lineage["roots"]):
        _walk(r, "", idx == len(lineage["roots"]) - 1, True)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print LoopDiT-Lab experiment lineage tree.")
    parser.add_argument("--registry", type=Path, default=Path("configs/initial_experiments.yaml"))
    parser.add_argument("--compiled-dir", type=Path, default=Path("configs/compiled"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    lineage = build_lineage(args.registry, args.compiled_dir)
    if args.json:
        print(json.dumps(lineage, indent=2))
    else:
        print(format_lineage_tree(lineage))


if __name__ == "__main__":
    main()
