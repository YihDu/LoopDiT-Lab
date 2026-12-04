#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python="${LOOPDIT_PYTHON:-/home/jovyan/projects/loopdit/.pixi/envs/default/bin/python}"
gpus="${GPUS_PER_NODE:-4}"
case "$gpus" in 1|4|8) ;; *) echo 'Single-node supports 1, 4 or 8 GPUs' >&2; exit 2;; esac
if [[ " $* " == *' --dry-run '* ]]; then exec "$python" scripts/campaign_worker.py train "$@"; fi
source "$here/bind_allocated_gpus.sh" "$gpus"
exec "$python" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$gpus" scripts/campaign_worker.py train "$@"
