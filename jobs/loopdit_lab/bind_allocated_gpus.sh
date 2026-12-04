#!/usr/bin/env bash
# Source only on an allocated node. Maps Kubernetes NVIDIA_VISIBLE_DEVICES UUIDs
# to verified numeric CUDA_VISIBLE_DEVICES indices under PCI_BUS_ID ordering.
expected="${1:?expected GPU count required}"
allocation="${NVIDIA_VISIBLE_DEVICES:-}"
if [[ -z "$allocation" || "$allocation" == "all" || "$allocation" == "none" || "$allocation" == "void" ]]; then
  echo "Invalid NVIDIA_VISIBLE_DEVICES='$allocation'" >&2
  exit 3
fi
IFS=',' read -r -a allocated <<< "$allocation"
[[ "$expected" =~ ^[1-9][0-9]*$ && ${#allocated[@]} -eq "$expected" ]] || { echo 'Invalid allocation count' >&2; exit 3; }

declare -A seen_uuid=()
indices=()
for uuid in "${allocated[@]}"; do
  [[ "$uuid" =~ ^GPU-[a-fA-F0-9-]+$ && -z "${seen_uuid[$uuid]:-}" ]] || { echo 'Invalid or duplicate GPU UUID allocation' >&2; exit 3; }
  seen_uuid[$uuid]=1
  idx="$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v target="$uuid" '$2==target {print $1; exit}')"
  [[ -n "$idx" ]] || { echo "Allocated GPU unavailable: $uuid" >&2; exit 3; }
  indices+=("$idx")
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(IFS=','; echo "${indices[*]}")"
echo "[GPU Bind] Host=$(hostname) NVIDIA_VISIBLE_DEVICES=$allocation -> CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
