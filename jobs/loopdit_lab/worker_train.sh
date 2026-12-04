#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
action="$(basename "${BASH_SOURCE[0]}" .sh)"
exec "${LOOPDIT_PYTHON:-/home/jovyan/projects/loopdit/.pixi/envs/default/bin/python}" scripts/campaign_worker.py "${action#worker_}" "$@"
