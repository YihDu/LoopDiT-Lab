#!/usr/bin/env bash
set -euo pipefail
REPO="/home/jovyan/projects/loopdit/new/LoopDiT-Lab"
PYTHON="/home/jovyan/projects/loopdit/.pixi/envs/default/bin/python"
NGPUS="${NGPUS:?NGPUS required}"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4

source "$REPO/jobs/loopdit_lab/bind_allocated_gpus.sh" "$NGPUS"
if [[ "$NGPUS" -eq 1 ]]; then
  export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0
  exec "$PYTHON" scripts/overnight_worker.py "$@"
else
  exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPUS" scripts/overnight_worker.py "$@"
fi
