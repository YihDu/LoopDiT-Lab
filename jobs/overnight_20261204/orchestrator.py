#!/usr/bin/env python3
"""High-utilization 16-GPU (H20Z 143GB) overnight orchestrator (21:45 -> 07:45 CST).

- Wave A (16 x 1-GPU = 16 GPUs, per_gpu_bs=256, ZERO DDP/NCCL overhead, ~95%+ H20Z util):
    4 Multi-Epoch 50K crossover runs (40K steps ~ 205 ep)
  + 12 Full ImageNet-1K (1.28M) 100K-step Q0-Q3 core ablations
- Wave B (8 x 2-GPU = 16 GPUs, per_gpu_bs=128, SiT-B 768d Scale-Up, 200K steps on Full ImageNet-1K)
- Incrementally publishes structured results + EMA milestones to private HF (YihDu/LoopDiT-Lab-runs)
  and refreshes docs/site/data/dashboard.json whenever any job completes.
- Enforces a hard 07:45 CST cutoff so all 16 GPUs are cleanly freed before 08:00 AM.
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

# Hard cutoff: 2026-12-05 07:45:00 CST
CUTOFF_CST = datetime(2026, 12, 5, 7, 45, 0, tzinfo=CST)

BASE_50K = str(ROOT / "configs/overnight/base_50k.yaml")
BASE_FULL = str(ROOT / "configs/overnight/base_full.yaml")

PHASES = [
    {
        "id": "waveA_16x1gpu_sit_s",
        "title": "Wave A · 16×1卡满载并发 (4组 50K多Epoch反超 + 12组 Full-1.28M Q0-Q3核心)",
        "ngpus": 1,
        "per_gpu_bs": 256,
        "cpus": 8,
        "mem": "64Gi",
        "jobs": [
            # 4 Multi-Epoch 50K Crossover runs (40K steps ~ 205 epochs)
            {"arm": "OV1-BASE-D12", "atlas_arm": "BASE-D12", "base_config": BASE_50K, "steps": 40000, "milestones": "2000,5000,10000,20000,30000,40000", "modern": False, "scale": "S"},
            {"arm": "OV1-BASE-TALL-D12", "atlas_arm": "BASE-TALL-D12", "base_config": BASE_50K, "steps": 40000, "milestones": "2000,5000,10000,20000,30000,40000", "modern": False, "scale": "S"},
            {"arm": "OV1-LOOP-S2", "atlas_arm": "LOOP-S2", "base_config": BASE_50K, "steps": 40000, "milestones": "2000,5000,10000,20000,30000,40000", "modern": False, "scale": "S"},
            {"arm": "OV1-ADAPT-GATE", "atlas_arm": "Q2-ADAPT-GATE", "base_config": BASE_50K, "steps": 40000, "milestones": "2000,5000,10000,20000,30000,40000", "modern": False, "scale": "S"},
            # 12 Full ImageNet-1K (1.28M) 100K-step Q0-Q3 core ablations
            {"arm": "OV2-BASE-D12", "atlas_arm": "BASE-D12", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": False, "scale": "S"},
            {"arm": "OV2-BASE-D8", "atlas_arm": "BASE-D8", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": False, "scale": "S"},
            {"arm": "OV2-BASE-TALL-D12", "atlas_arm": "BASE-TALL-D12", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": False, "scale": "S"},
            {"arm": "OV2-MODERN-D12", "atlas_arm": "MODERN-D12", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": True, "scale": "S"},
            {"arm": "OV2-PURE-080", "atlas_arm": "Q1-PURE-080", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": False, "scale": "S"},
            {"arm": "OV2-VISIT-NORM", "atlas_arm": "Q1-VISIT-NORM", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": False, "scale": "S"},
            {"arm": "OV2-LOOP-S2", "atlas_arm": "LOOP-S2", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": False, "scale": "S"},
            {"arm": "OV2-ADAPT-GATE", "atlas_arm": "Q2-ADAPT-GATE", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": False, "scale": "S"},
            {"arm": "OV2-MODERN-LOOP", "atlas_arm": "Q2-MODERN-LOOP", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": True, "scale": "S"},
            {"arm": "OV2-REINJ-ADD", "atlas_arm": "Q2-REINJ-ADD", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": True, "scale": "S"},
            {"arm": "OV2-LIFT-TRAJ", "atlas_arm": "Q3-TRAJ-SUP", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": True, "scale": "S"},
            {"arm": "OV2-SELF-DISTILL", "atlas_arm": "Q3-SELF-DISTILL", "base_config": BASE_FULL, "steps": 100000, "milestones": "25000,50000,75000,100000", "modern": True, "scale": "S"},
        ],
    },
    {
        "id": "waveB_8x2gpu_sit_b",
        "title": "Wave B · 8×2卡 SiT-B (768d) 放大尺度验证 (200K steps ≈ 40 ep)",
        "ngpus": 2,
        "per_gpu_bs": 128,
        "cpus": 16,
        "mem": "128Gi",
        "jobs": [
            {"arm": "OVB-MODERN-D12", "atlas_arm": "MODERN-D12", "base_config": BASE_FULL, "steps": 200000, "milestones": "50000,100000,150000,200000", "modern": True, "scale": "B"},
            {"arm": "OVB-BASE-TALL-D12", "atlas_arm": "BASE-TALL-D12", "base_config": BASE_FULL, "steps": 200000, "milestones": "50000,100000,150000,200000", "modern": True, "scale": "B"},
            {"arm": "OVB-MODERN-LOOP", "atlas_arm": "Q2-MODERN-LOOP", "base_config": BASE_FULL, "steps": 200000, "milestones": "50000,100000,150000,200000", "modern": True, "scale": "B"},
            {"arm": "OVB-REINJ-ADD", "atlas_arm": "Q2-REINJ-ADD", "base_config": BASE_FULL, "steps": 200000, "milestones": "50000,100000,150000,200000", "modern": True, "scale": "B"},
            {"arm": "OVB-LIFT-TRAJ", "atlas_arm": "Q3-TRAJ-SUP", "base_config": BASE_FULL, "steps": 200000, "milestones": "50000,100000,150000,200000", "modern": True, "scale": "B"},
            {"arm": "OVB-SELF-DISTILL", "atlas_arm": "Q3-SELF-DISTILL", "base_config": BASE_FULL, "steps": 200000, "milestones": "50000,100000,150000,200000", "modern": True, "scale": "B"},
            {"arm": "OVB-DEEP-SUP", "atlas_arm": "Q3-DEEP-SUP", "base_config": BASE_FULL, "steps": 200000, "milestones": "50000,100000,150000,200000", "modern": True, "scale": "B"},
            {"arm": "OVB-TBPTT-G2", "atlas_arm": "Q3-TBPTT-G2", "base_config": BASE_FULL, "steps": 200000, "milestones": "50000,100000,150000,200000", "modern": True, "scale": "B"},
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


def submit_packed_node(phase: dict, node_idx: int, node_jobs: list[dict]) -> str:
    ngpus_per_job = int(phase["ngpus"])
    wrapper_dir = RUNS_ROOT / CAMPAIGN / phase["id"] / "_launchers"
    wrapper_dir.mkdir(parents=True, exist_ok=True)
    manifest_json = wrapper_dir / f"node{node_idx}_manifest.json"
    manifest_json.write_text(
        json.dumps(
            {
                "campaign": CAMPAIGN,
                "phase_id": phase["id"],
                "runs_root": str(RUNS_ROOT),
                "ngpus_per_job": ngpus_per_job,
                "per_gpu_bs": int(phase["per_gpu_bs"]),
                "log_dir": str(RUNS_ROOT / CAMPAIGN / phase["id"] / "_logs"),
                "jobs": node_jobs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    wrapper = wrapper_dir / f"launch_node{node_idx}_8gpu.sh"
    wrapper.write_text(
        "#!/usr/bin/env bash\n"
        f"#SBATCH --job-name=loopdit-{phase['id'][:8]}-n{node_idx}\n"
        "#SBATCH --nodes=1\n"
        "#SBATCH --ntasks=1\n"
        "#SBATCH --gpus-per-task=nvidia.com/gpu:8\n"
        "#SBATCH --cpus-per-task=64\n"
        "#SBATCH --mem-per-task=384Gi\n"
        "set -euo pipefail\n"
        f"exec bash {shlex.quote(str(ROOT / 'jobs/overnight_20261204/entry_8gpu_packed.sh'))} {shlex.quote(str(manifest_json))}\n",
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
    arms = [j["arm"] for j in node_jobs]
    log(f"SUBMITTED PACKED 8-GPU NODE {node_idx} ({len(node_jobs)}x{ngpus_per_job}GPU: {arms}) -> {out.splitlines()[0]}")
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
        lines.append("| Arm | Scale | Status | Step | Best K | Val x0-MSE | Val v-MSE |")
        lines.append("| :--- | :---: | :--- | ---: | ---: | ---: | ---: |")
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
            lines.append(f"| `{j['arm']}` | {j.get('scale', 'S')} | `{st}` | {step_s} | {best_k} | {best_x0} | {best_v} |")
        lines.append("")
    out_md = RUNS_ROOT / CAMPAIGN / "OVERNIGHT_SUMMARY.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def sync_and_publish(tag: str) -> None:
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
        log(f"PUBLISHED [{tag}]: collected={res['collected_runs']} dashboard_runs={res['dashboard_runs']} hf_uploaded={len(res['hf_sync'].get('uploaded', []))}")
    except Exception as e:
        log(f"WARN publish_results error [{tag}]: {type(e).__name__}: {e}")


def main() -> None:
    log(f"Starting high-util 16-GPU orchestrator ({CAMPAIGN}), hard cutoff at {CUTOFF_CST.isoformat()}")
    active_kjobs: list[str] = []

    for phase in PHASES:
        if now_cst() >= CUTOFF_CST:
            log("Cutoff reached before next phase; stopping cleanly.")
            break

        log(f"=== STARTING {phase['title']} ===")
        phase_jobs = phase["jobs"]
        submitted_map: dict[str, str] = {}
        last_completed_count = 0

        pending_jobs = []
        for j in phase_jobs:
            rdir = run_dir(RUNS_ROOT, CAMPAIGN, phase["id"], j["arm"], 42)
            prev = read_json(rdir / "run_manifest.json", {})
            if prev.get("status") == "completed":
                log(f"SKIP {j['arm']} (already completed)")
                continue
            pending_jobs.append(j)

        jobs_per_node = 8 // int(phase["ngpus"])
        for node_idx, start in enumerate(range(0, len(pending_jobs), jobs_per_node)):
            chunk = pending_jobs[start : start + jobs_per_node]
            jn = submit_packed_node(phase, node_idx, chunk)
            if jn:
                active_kjobs.append(jn)
                for j in chunk:
                    submitted_map[j["arm"]] = jn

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

            comp_cnt = sum(1 for s in statuses.values() if s == "completed")
            fail_cnt = sum(1 for s in statuses.values() if s == "failed")
            run_cnt = sum(1 for s in statuses.values() if s == "running")
            log(f"[{phase['id']}] running={run_cnt} completed={comp_cnt}/{len(phase_jobs)} failed={fail_cnt}")

            if comp_cnt > last_completed_count:
                last_completed_count = comp_cnt
                sync_and_publish(f"{phase['id']}_{comp_cnt}done")

            if all(s in {"completed", "failed"} for s in statuses.values()):
                log(f"=== FINISHED {phase['id']}: completed={comp_cnt}, failed={fail_cnt} ===")
                sync_and_publish(f"{phase['id']}_final")
                break

            if now_cst() >= CUTOFF_CST:
                log("HARD CUTOFF 07:45 CST REACHED! Releasing all overnight jobs and publishing.")
                delete_kjobs(active_kjobs)
                sync_and_publish(f"{phase['id']}_cutoff")
                return

            time.sleep(60)

    log("ALL OVERNIGHT WAVES COMPLETE!")
    sync_and_publish("final")


if __name__ == "__main__":
    main()
