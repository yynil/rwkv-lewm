# Two visual paths in PushT

[Paired results](../../../docs/pusht-flow-v3/lighting.md) · [V3 setup](../README.md)

This optional CPU diagnostic uses the existing V3-A seed 1000 EMA. It leaves the production queue and evaluation panels untouched. The control script uses spawned simulator workers and changes which path sees dim input. The oracle condition uses exact block pose exclusively for diagnosis. The probe script compares a PushT-trained ViT-Tiny with a frozen ImageNet DeiT-Tiny and fits linear readouts using simulator pose labels. The pretrained DeiT never supplies actions.

Use the same V3 dependencies, data and environment as the original run. Set LEWM_ROOT and RL_HOME as in the [parent instructions](../README.md). Run the following in Bash from the checkout root, with a fresh scratch directory. Both weight files are checked by SHA-256. A separately trained policy or encoder requires new fingerprints and should be labeled separately.

```bash
set -eu
export CUDA_VISIBLE_DEVICES=''
diag=$(mktemp -d)
cp experiments/pusht_rl_v3/lighting/*.py "$diag/"
cp "$RL_HOME/runs/A/1000/sft-final.pt" "$diag/A-1000.pt"
uv pip install --python .venv/bin/python --no-deps --target "$diag/deps" timm==1.0.22 torchvision==0.26.0
curl -fLsS https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/resolve/80e968688553f219e4a86f940ed945a23709c16f/model.safetensors -o "$diag/model.safetensors"
bash "$RL_HOME/code/launch.sh" "$diag/control.py"
bash "$RL_HOME/code/launch.sh" "$diag/probe.py"
(cd "$diag" && "$LEWM_ROOT/.venv/bin/python" -B report.py > lighting.md)
```

The original control runs used separate invocations for the correction and privileged-pose checks. The script here consolidates the six conditions. The seed, action noise stream and batch grouping are fixed for every condition. The V3 environment uses Python 3.11 and PyTorch 2.11. CPU numerics and simulator versions can change individual trajectories. We report matched comparisons within this diagnostic only.
