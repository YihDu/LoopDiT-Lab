#!/usr/bin/env bash
#SBATCH --job-name=loopdit-ov-4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=nvidia.com/gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-task=192Gi

set -euo pipefail
REPO="/home/jovyan/projects/loopdit/new/LoopDiT-Lab"
PYTHON="/home/jovyan/projects/loopdit/.pixi/envs/default/bin/python"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4

source "$REPO/jobs/loopdit_lab/bind_allocated_gpus.sh" 4
exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=4 scripts/overnight_worker.py "$@"
