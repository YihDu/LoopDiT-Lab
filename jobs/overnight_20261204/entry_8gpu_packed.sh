#!/usr/bin/env bash
# Packed full-node 8-GPU launcher: runs 8x1-GPU or 4x2-GPU jobs inside ONE 8-GPU pod (zero cluster fragmentation).
set -euo pipefail
REPO="/home/jovyan/projects/loopdit/new/LoopDiT-Lab"
PYTHON="/home/jovyan/projects/loopdit/.pixi/envs/default/bin/python"
MANIFEST_JSON="${1:?packed node manifest json required}"

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4

source "$REPO/jobs/loopdit_lab/bind_allocated_gpus.sh" 8
IFS=',' read -r -a GPU_INDICES <<< "$CUDA_VISIBLE_DEVICES"
if [[ "${#GPU_INDICES[@]}" -ne 8 ]]; then
  echo "Expected 8 mapped GPU indices, got ${#GPU_INDICES[@]} ($CUDA_VISIBLE_DEVICES)" >&2
  exit 3
fi

exec "$PYTHON" - "$MANIFEST_JSON" "${GPU_INDICES[@]}" <<'PY'
import json, os, subprocess, sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
gpu_indices = sys.argv[2:]
assert len(gpu_indices) == 8, gpu_indices

python_bin = "/home/jovyan/projects/loopdit/.pixi/envs/default/bin/python"
repo = "/home/jovyan/projects/loopdit/new/LoopDiT-Lab"
ngpus = int(manifest["ngpus_per_job"])
jobs = manifest["jobs"]
assert len(jobs) * ngpus <= 8

log_dir = Path(manifest["log_dir"])
log_dir.mkdir(parents=True, exist_ok=True)

procs = []
for slot_idx, job in enumerate(jobs):
    assigned = gpu_indices[slot_idx * ngpus : (slot_idx + 1) * ngpus]
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = ",".join(assigned)
    args = [
        "--campaign", manifest["campaign"],
        "--phase", manifest["phase_id"],
        "--arm", job["arm"],
        "--atlas-arm", job["atlas_arm"],
        "--base-config", job["base_config"],
        "--runs-root", manifest["runs_root"],
        "--steps", str(job["steps"]),
        "--milestones", job["milestones"],
        "--per-gpu-bs", str(manifest["per_gpu_bs"]),
        "--scale", job.get("scale", "S"),
    ]
    if job.get("modern"):
        args.append("--modern")

    if ngpus == 1:
        env["RANK"] = "0"
        env["WORLD_SIZE"] = "1"
        env["LOCAL_RANK"] = "0"
        cmd = [python_bin, "scripts/overnight_worker.py", *args]
    else:
        port = str(29510 + slot_idx)
        cmd = [
            python_bin, "-m", "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={ngpus}",
            f"--master_port={port}",
            "scripts/overnight_worker.py",
            *args,
        ]

    log_file = (log_dir / f"{job['arm']}.log").open("w", encoding="utf-8")
    print(f"[PACKED NODE] Launch {job['arm']} on GPUs={assigned} -> {log_file.name}", flush=True)
    p = subprocess.Popen(cmd, cwd=repo, env=env, stdout=log_file, stderr=subprocess.STDOUT)
    procs.append((job["arm"], p, log_file))

failed = []
for arm, p, lf in procs:
    rc = p.wait()
    lf.close()
    print(f"[PACKED NODE] Finished {arm} rc={rc}", flush=True)
    if rc != 0:
        failed.append((arm, rc))

if failed:
    print(f"[PACKED NODE] Failures: {failed}", file=sys.stderr, flush=True)
    sys.exit(1)
PY
