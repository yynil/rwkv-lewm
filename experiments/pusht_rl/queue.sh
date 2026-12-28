#!/usr/bin/env bash
set -euo pipefail
cd "$RL_HOME"
exec 8>queue.lock
flock -n 8 || exit 1
if [[ -f data/replay.pt && ! -e replay.ok ]]; then
    bash code/free.sh check_resume.py data/replay.pt
    touch replay.ok
fi
for seed in 1000 2000 3000 4000; do
    root=runs/$seed
    if [[ -e "$root/complete.json" ]]; then continue; fi
    if [[ ! -e "$root/sft-final.pt" ]]; then
        bash code/free.sh sft.py "$seed"
    fi
    bash code/free.sh learn.py "$seed"
done
