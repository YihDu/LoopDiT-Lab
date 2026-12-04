#!/usr/bin/env bash
set -euo pipefail
entry="$(realpath "${1:?entry script required}")"
action="${2:---dry-run}"
[[ -f "$entry" ]] || { echo 'Entry not found' >&2; exit 1; }
cmd=(kubectl kjob create slurm --profile slurm-profile --namespace "${KUBE_USER_NAMESPACE:-UNSET}" --localqueue "${KUEUE_USER_QUEUE:-UNSET}")
case "$action" in
  --dry-run) printf '%q ' "${cmd[@]}" --dry-run client -o yaml -- "$entry"; printf '\n'; exit 0;;
  --submit) : "${KUBE_USER_NAMESPACE:?missing namespace}" "${KUEUE_USER_QUEUE:?missing queue}";;
  *) echo 'Expected --dry-run or --submit' >&2; exit 2;;
esac
http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY= all_proxy= ALL_PROXY= "${cmd[@]}" -- "$entry"
