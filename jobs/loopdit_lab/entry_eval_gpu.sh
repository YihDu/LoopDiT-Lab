#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ " $* " != *' --dry-run '* ]]; then source "$here/bind_allocated_gpus.sh" 1; fi
exec bash "$here/worker_eval.sh" "$@"
