#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python="${LOOPDIT_PYTHON:-/home/jovyan/projects/loopdit/.pixi/envs/default/bin/python}"
if [[ " $* " == *' --dry-run '* ]]; then exec "$python" scripts/campaign_worker.py train "$@"; fi
node_rank="${NODE_RANK:-${SLURM_NODEID:-${SLURM_PROCID:-${JOB_COMPLETION_INDEX:?node rank required}}}}"
if [[ -z "${MASTER_ADDR:-}" ]]; then
  if command -v scontrol >/dev/null 2>&1 && [[ -n "${SLURM_JOB_NODELIST:-}" ]]; then
    MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
  elif [[ -n "${SLURM_STEP_NODELIST:-}" ]]; then
    MASTER_ADDR="$(printf '%s\n' "$SLURM_STEP_NODELIST" | tr ',' '\n' | head -n 1)"
  else
    echo "MASTER_ADDR rendezvous host required" >&2
    exit 2
  fi
fi
MASTER_PORT="${MASTER_PORT:-29500}"
RDZV_ID="${RDZV_ID:-${SLURM_JOB_ID:-loopdit_2node}}"
[[ "$node_rank" == 0 || "$node_rank" == 1 ]] || exit 2
source "$here/bind_allocated_gpus.sh" 8
exec "$python" -m torch.distributed.run --nnodes=2 --nproc_per_node=8 --node_rank="$node_rank" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" --rdzv_id="$RDZV_ID" scripts/campaign_worker.py train "$@"
