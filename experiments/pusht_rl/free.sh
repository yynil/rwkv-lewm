#!/usr/bin/env bash
set -euo pipefail
cd "$RL_HOME"
exec 9>"$RL_HOME/run.lock"
flock -n 9 || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
idx="${RL_GPU:-3}"
uuid=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$uuid"
idle() {
  local mem util
  read -r mem util < <(nvidia-smi -i "$uuid" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits | tr -d ',')
  (( mem >= 21500 && util <= 10 )) && [[ -z "$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader)" ]] && (( $(df -Pk .|awk 'END{print $4}') > 30000000 ))
}
while true; do
  if idle; then sleep 10; if idle; then break; fi; fi
  echo 'Waiting for an idle GPU'; sleep 60
done
entry=$1
shift
exec bash "$RL_HOME/code/run.sh" "$RL_HOME/code/$entry" "$@"
