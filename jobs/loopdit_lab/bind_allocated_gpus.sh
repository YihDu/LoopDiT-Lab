#!/usr/bin/env bash
# Source only on an allocated node. UUID visibility avoids host/container index ambiguity.
expected="${1:?expected GPU count required}"
allocation="${NVIDIA_VISIBLE_DEVICES:-}"
IFS=',' read -r -a allocated <<< "$allocation"
[[ "$expected" =~ ^[1-9][0-9]*$ && ${#allocated[@]} -eq "$expected" ]] || { echo 'Invalid allocation count' >&2; exit 3; }
declare -A seen_uuid=()
for uuid in "${allocated[@]}"; do
  [[ "$uuid" =~ ^GPU-[a-fA-F0-9-]+$ && -z "${seen_uuid[$uuid]:-}" ]] || { echo 'Invalid or duplicate GPU UUID allocation' >&2; exit 3; }
  seen_uuid[$uuid]=1
  nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -Fxq -- "$uuid" || { echo 'Allocated GPU unavailable' >&2; exit 3; }
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$allocation"
