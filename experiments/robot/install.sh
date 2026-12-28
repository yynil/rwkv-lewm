#!/usr/bin/env bash
# Run in a clean experiment directory. No system package or driver updates.
set -eu
cd "$(dirname "$0")"
mkdir -p logs outputs frames results checkpoints
rev=9f4476652dc4371618fcbe1607620e2e3b9e46a2
if [[ ! -e upstream ]]; then
    curl -fLsS --retry 2 "https://codeload.github.com/huggingface/lerobot/tar.gz/$rev" -o lerobot.tar.gz
    echo "fd0c07062334ef43d6d609037b254155628d93e639a48ff9b66d0202bb10ccf9  lerobot.tar.gz" | sha256sum -c -
    tar xzf lerobot.tar.gz
    mv "lerobot-$rev" upstream
fi
for env in .venv .libero; do
    if [[ ! -x "$env/bin/python" ]]; then uv venv --python 3.12 "$env"; fi
done
uv pip install --python .venv/bin/python --torch-backend=cpu './upstream[metaworld,aloha,evaluation]' 'torch==2.15.0' 'torchvision==0.29.2' 'mujoco==3.8.1' matplotlib
uv pip install --python .libero/bin/python --torch-backend=cpu './upstream[libero,evaluation]' 'torch==2.15.0' 'torchvision==0.29.2'
for env in .venv .libero; do uv pip check --python "$env/bin/python"; done
