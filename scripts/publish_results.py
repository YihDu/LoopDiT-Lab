#!/usr/bin/env python3
"""End-to-end post-run pipeline: collect structured results -> sync private HF -> export site dashboard.json."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from scripts.collect_results import collect_results
from scripts.export_site_data import export_dashboard_data
from scripts.sync_hf import sync

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "YihDu/LoopDiT-Lab-runs"


def publish_results(
    *,
    runs_root: str | Path,
    campaign: str = "progressive_16gpu",
    repo_root: str | Path = ROOT,
    studies_dir: str | Path | None = None,
    site_output: str | Path | None = None,
    hf_repo: str = DEFAULT_REPO,
    hf_mode: str = "metadata",
    include_optimizer: bool = False,
    skip_hf: bool = False,
    dry_run: bool = False,
    hf_api: Any = None,
) -> dict[str, Any]:
    repo_root = Path(repo_root)
    studies_path = Path(studies_dir) if studies_dir is not None else repo_root / "docs" / "studies"
    site_json = Path(site_output) if site_output is not None else repo_root / "docs" / "site" / "data" / "dashboard.json"

    collected = collect_results(
        runs_root,
        campaign,
        studies=None if dry_run else studies_path,
    )

    hf_result: dict[str, Any] = {"skipped": True}
    if not skip_hf:
        campaign_dir = Path(runs_root) / campaign
        hf_result = sync(
            campaign_dir,
            repo_id=hf_repo,
            mode=hf_mode,
            include_optimizer=include_optimizer,
            dry_run=dry_run,
            api=hf_api,
        )

    bundle = export_dashboard_data(repo_root=repo_root)
    if not dry_run:
        site_json.parent.mkdir(parents=True, exist_ok=True)
        site_json.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "campaign": campaign,
        "collected_runs": len(collected),
        "hf_repo": hf_repo,
        "hf_mode": hf_mode,
        "hf_sync": hf_result,
        "site_output": str(site_json),
        "dashboard_runs": len(bundle.get("runs", [])),
        "dry_run": dry_run,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root", type=Path, default=Path(os.environ.get("LOOPDIT_RUNS_ROOT", "runs")))
    p.add_argument("--campaign", default="progressive_16gpu")
    p.add_argument("--repo-id", default=os.environ.get("LOOPDIT_HF_REPO", DEFAULT_REPO))
    p.add_argument("--hf-mode", choices=["metadata", "milestones", "full"], default="metadata")
    p.add_argument("--include-optimizer", action="store_true")
    p.add_argument("--skip-hf", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    out = publish_results(
        runs_root=a.runs_root,
        campaign=a.campaign,
        hf_repo=a.repo_id,
        hf_mode=a.hf_mode,
        include_optimizer=a.include_optimizer,
        skip_hf=a.skip_hf,
        dry_run=a.dry_run,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
