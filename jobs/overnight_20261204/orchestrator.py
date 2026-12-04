#!/usr/bin/env python3
"""Autonomous 16-GPU overnight orchestrator (21:30 -> 07:45 CST).

- Runs 3 sequential phases, each using strictly 16 GPUs (4 parallel 4-GPU single-node jobs).
- Monitors completion via canonical run_manifest.json + kubectl pod status.
- After every phase completes, publishes structured results + EMA milestones to private HF
  (YihDu/LoopDiT-Lab-runs) and refreshes docs/site/data/dashboard.json live.
- Enforces a hard 07:45 CST cutoff so all 16 GPUs are cleanly released before 08:00 AM.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from loopdit.storage.layout import read_json, run_dir
from scripts.publish_results import publish_results

ROOT = Path("/home/jovyan/projects/loopdit/new/LoopDiT-Lab")
RUNS_ROOT = Path("/data/dyh/loopdit/runs")
CAMPAIGN = "overnight_20261204"
HF_REPO = "YihDu/LoopDiT-Lab-runs"
NAMESPACE = os.environ.get("KUBE_USER_NAMESPACE", "user-yihangcs")
QUEUE = os.environ.get("KUEUE_USER_QUEUE", "user-queue-yihangcs")
CST = timezone(timedelta(hours=8))

# Hard cutoff: 2026-12-05 07:45:00 CST (15 min safety margin before 08:00 AM)
CUTOFF_CST = datetime(2026, 12, 5, 7, 45, 0, tzinfo=CST)

PHASES = [
    {
        "id": "phase1_multiepoch_50k",
        "title": "Phase 1 · 50K 多 Epoch 正则化反超实证 (40K steps ≈ 205 ep)",
        "base_config": str(ROOT / "configs/overnight/base_50k.yaml"),
        "steps": 40000,
        "milestones": "2000,5000,10000,20000,30000,40000",
        "jobs": [
            {"arm": "OV1-BASE-D12", "atlas_arm": "BASE-D12", "modern": False},
            {"arm": "OV1-BASE-TALL-D12", "atlas_arm": "BASE-TALL-D12", "modern": False},
            {"arm": "OV1-LOOP-S2", "atlas_arm": "LOOP-S2", "modern": False},
            {"arm": "OV1-ADAPT-GATE", "atlas_arm": "Q2-ADAPT-GATE", "modern": False},
        ],
    },
    {
        "id": "phase2_modern_supervision_full",
        "title": "Phase 2 · Full ImageNet-1K 现代主干 + 监督外推对决 (100K steps ≈ 20 ep)",
        "base_config": str(ROOT / "configs/overnight/base_full.yaml"),
        "steps": 100000,
        "milestones": "25000,50000,75000,100000",
        "jobs": [
            {"arm": "OV2-MODERN-D12", "atlas_arm": "MODERN-D12", "modern": True},
            {"arm": "OV2-MODERN-LOOP", "atlas_arm": "Q2-MODERN-LOOP", "modern": True},
            {"arm": "OV2-LIFT-TRAJ", "atlas_arm": "Q3-TRAJ-SUP", "modern": True},
            {"arm": "OV2-SELF-DISTILL", "atlas_arm": "Q3-SELF-DISTILL", "modern": True},
        ],
    },
    {
        "id": "phase3_classic_and_reinj_full",
        "title": "Phase 3 · Full ImageNet-1K 经典锚点 + 重注与 DeepSup (100K steps ≈ 20 ep)",
        "base_config": str(ROOT / "configs/overnight/base_full.yaml"),
        "steps": 100000,
        "milestones": "25000,50000,75000,100000",
        "jobs": [
            {"arm": "OV3-BASE-D12", "atlas_arm": "BASE-D12", "modern": False},
            {"arm": "OV3-BASE-TALL-D12", "atlas_arm": "BASE-TALL-D12", "modern": False},
            {"arm": "OV3-REINJ-ADD", "atlas_arm": "Q2-REINJ-ADD", "modern": True},
            {"arm": "OV3-DEEP-SUP", "atlas_arm": "Q3-DEEP-SUP", "modern": True},
        ],
    },
]


def now_cst() -> datetime:
    return datetime.now(CST)


def log(msg: str) -> None:
    print(f"[{now_cst().strftime('%Y-%m-%d %H:%M:%S CST')}] {msg}", flush=True)


def clean_kube_env() -> dict[str, str]:
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        env.pop(k, None)
    return env


def submit_4gpu_job(phase: dict, job: dict) -> str:
    arm = job["arm"]
    wrapper_dir = RUNS_ROOT / CAMPAIGN / phase["id"] / "_launchers"
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    wrapper = wrapper_dir / f"launch_{arm}.sh"
    args = [
        "--campaign", CAMPAIGN,
        "--phase", phase["id"],
        "--arm", arm,
        "--atlas-arm", job["atlas_arm"],
        "--base-config", phase["base_config"],
        "--runs-root", str(RUNS_ROOT),
        "--steps", str(phase["steps"]),
        "--milestones", phase["milestones"],
    ]
    if job.get("modern"):
        args.append("--modern")

    wrapper.write_text(
        "#!/usr/bin/env bash\n"
        f"#SBATCH --job-name=loopdit-{arm.lower()}\n"
        "#SBATCH --nodes=1\n"
        "#SBATCH --ntasks=1\n"
        "#SBATCH --gpus-per-task=nvidia.com/gpu:4\n"
        "#SBATCH --cpus-per-task=32\n"
        "#SBATCH --mem-per-task=192Gi\n"
        "set -euo pipefail\n"
        f"exec bash {shlex.quote(str(ROOT / 'jobs/overnight_20261204/entry_4gpu.sh'))} {shlex.join(args)}\n",
        encoding="utf-8",
    )
    wrapper.chmod(0o755)
    cmd = [
        "kubectl", "kjob", "create", "slurm",
        "--profile", "slurm-profile",
        "--namespace", NAMESPACE,
        "--localqueue", QUEUE,
        "--", str(wrapper),
    ]
    res = subprocess.run(cmd, env=clean_kube_env(), capture_output=True, text=True, check=True)
    out = (res.stdout + "\n" + res.stderr).strip()
    log(f"SUBMITTED {arm} (4 GPUs) -> {out}")
    # Parse job name like `job.batch/slurm-profile-slurm-xxxxx created`
    for tok in out.split():
        if tok.startswith("job.batch/"):
            return tok.split("/", 1)[1]
    return ""


def delete_kjobs(job_names: list[str]) -> None:
    for jn in job_names:
        if not jn:
            continue
        log(f"CLEANUP deleting kjob {jn}")
        subprocess.run(
            ["kubectl", "delete", "job", jn, "-n", NAMESPACE, "--ignore-not-found"],
            env=clean_kube_env(),
            capture_output=True,
            text=True,
        )


def write_summary_md() -> None:
    lines = [
        f"# LoopDiT-Lab 16 卡整晚实验汇总 (`{CAMPAIGN}`)",
        "",
        f"> 更新时间：`{now_cst().strftime('%Y-%m-%d %H:%M:%S CST')}` | 私有 HF：`{HF_REPO}`",
        "",
    ]
    for ph in PHASES:
        lines.append(f"## {ph['title']}")
        lines.append("")
        lines.append("| Arm | Status | Step | Best K | Val x0-MSE | Val v-MSE |")
        lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
        for j in ph["jobs"]:
            rdir = run_dir(RUNS_ROOT, CAMPAIGN, ph["id"], j["arm"], 42)
            m = read_json(rdir / "run_manifest.json", {})
            st = m.get("status", "pending")
            eval_files = sorted(rdir.glob("eval/val1024_probe_step_*/eval_summary.json"))
            step_s, best_k, best_x0, best_v = "-", "-", "-", "-"
            if eval_files:
                ev = read_json(eval_files[-1], {})
                step_s = str(ev.get("checkpoint_step", "-"))
                recs = ev.get("records", [])
                if recs:
                    best = min(recs, key=lambda r: r.get("metrics", {}).get("val_x0_mse", 1e9))
                    best_k = str(best.get("K", "-"))
                    best_x0 = f"{best['metrics']['val_x0_mse']:.5f}"
                    best_v = f"{best['metrics']['val_v_mse']:.5f}"
            lines.append(f"| `{j['arm']}` | `{st}` | {step_s} | {best_k} | {best_x0} | {best_v} |")
        lines.append("")
    out_md = RUNS_ROOT / CAMPAIGN / "OVERNIGHT_SUMMARY.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sync_and_publish(phase_id: str) -> None:
    write_summary_md()
    try:
        res = publish_results(
            runs_root=RUNS_ROOT,
            campaign=CAMPAIGN,
            repo_root=ROOT,
            hf_repo=HF_REPO,
            hf_mode="milestones",
            dry_run=False,
        )
        log(f"PUBLISHED after {phase_id}: collected={res['collected_runs']} dashboard_runs={res['dashboard_runs']} hf_uploaded={len(res['hf_sync'].get('uploaded', []))}")
    except Exception as e:
        log(f"WARN publish_results error after {phase_id}: {type(e).__name__}: {e}")


def main() -> None:
    log(f"Starting overnight 16-GPU orchestrator ({CAMPAIGN}), hard cutoff at {CUTOFF_CST.isoformat()}")
    active_kjobs: list[str] = []

    for phase in PHASES:
        if now_cst() >= CUTOFF_CST:
            log("Cutoff reached before starting next phase; stopping cleanly.")
            break

        log(f"=== STARTING {phase['title']} ===")
        phase_jobs = phase["jobs"]
        submitted_map: dict[str, str] = {}

        for j in phase_jobs:
            rdir = run_dir(RUNS_ROOT, CAMPAIGN, phase["id"], j["arm"], 42)
            prev = read_json(rdir / "run_manifest.json", {})
            if prev.get("status") == "completed":
                log(f"SKIP {j['arm']} (already completed)")
                continue
            jn = submit_4gpu_job(phase, j)
            if jn:
                submitted_map[j["arm"]] = jn
                active_kjobs.append(jn)

        # Poll until all 4 jobs in this phase reach completed/failed OR cutoff hits
        while True:
            statuses = {}
            for j in phase_jobs:
                rdir = run_dir(RUNS_ROOT, CAMPAIGN, phase["id"], j["arm"], 42)
                m = read_json(rdir / "run_manifest.json", {})
                st = m.get("status", "queued")
                jn = submitted_map.get(j["arm"], "")
                if st not in {"completed", "failed"} and jn:
                    chk = subprocess.run(
                        ["kubectl", "get", "job", jn, "-n", NAMESPACE, "-o", "jsonpath={.status.failed}"],
                        env=clean_kube_env(),
                        capture_output=True,
                        text=True,
                    )
                    if chk.returncode == 0 and chk.stdout.strip().isdigit() and int(chk.stdout.strip()) > 0:
                        st = "failed"
                statuses[j["arm"]] = st
            log(f"[{phase['id']}] statuses={statuses}")

            if all(s in {"completed", "failed"} for s in statuses.values()):
                log(f"=== FINISHED {phase['id']}: {statuses} ===")
                sync_and_publish(phase["id"])
                break

            if now_cst() >= CUTOFF_CST:
                log("HARD CUTOFF 07:45 CST REACHED! Stopping active overnight jobs and publishing partial results.")
                delete_kjobs(active_kjobs)
                sync_and_publish(f"{phase['id']}_cutoff")
                return

            time.sleep(60)

    log("ALL OVERNIGHT PHASES COMPLETE!")
    sync_and_publish("final")


if __name__ == "__main__":
    main()
