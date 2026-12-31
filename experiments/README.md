# Stateful PushT experiments

[Results](../docs/pusht-stateful/README.md) · [Checkpoint progress](../docs/pusht-stateful/progress.md)

These scripts use the repository's RWKV-v7 backend and a separate fused CUDA recurrence. The main comparisons use eight layers, conditional residual blocks, 192-dimensional latents and either full causal RoPE attention, RWKV-v7 or two repetitions of three recurrent layers followed by one local attention layer. A local layer retains two earlier tokens. Each action token represents five simulator steps.

| Directory | Role |
| --- | --- |
| `phase2` | Family-disjoint data, base layers, validation, simulator and planning |
| `stateful_cuda` | Fused x070 matrix recurrence with a differentiable terminal state, numerical checks and microbenchmarks |
| `trajectory` | Variable-length packing and reverse-mode differentiation across segments |
| `intact4` | Earlier six-layer comparison and shared actor, loss and controller code |
| `hybrid` | Paired eight-layer experiment with full-episode backpropagation |
| `diagnostics` | Frozen history and future probes, interventions and transfer |
| `ablation` | No actor training, joint training, and actor-only action gradients |
| `length` | 8-step and 16-step resets, continuous simulator bank and extrapolation |
| [`parallel`](parallel/README.md) | Optional paired evaluation shards and parallel cap16 updates |
| [`robot`](robot/README.md) | [Meta-World results](../docs/metaworld/README.md) and LeRobot simulation tests |
| [OpenCV PushT](smol_path/paired_kv/opencv_rules/README.md) | RGB-only controller, contact statistics and [LeRobot evaluation](smol_path/paired_kv/opencv_rules/LEROBOT.md) |

## Environment

Use a dedicated checkout and an isolated Python environment. The reference host used Linux, Python 3.11, PyTorch 2.11.0+cu130, CUDA 13.0 and an RTX 3090 Ti. Run from source with the repository on PYTHONPATH. The main package's Python version declaration applies to installing that package. These research scripts have a separate environment. Install PyTorch first, matching your CUDA toolkit. The environment scripts set import paths and change directory. Run each parenthesized command from the repository root.

```bash
python -m pip install -r experiments/requirements.txt
python -m pip install --no-deps --target experiments/.cemdeps stable-worldmodel==0.0.6
python -m pip install --no-deps --target experiments/phase2/.deps opencv-python-headless==4.12.0.88
python -m venv experiments/.plotenv
experiments/.plotenv/bin/python -m pip install numpy matplotlib
git clone https://github.com/zju3dv/SADL.git experiments/intact/upstream
git -C experiments/intact/upstream checkout --detach 193a50621ddfc47a5a5f07c5a93c700b2b22fefc
export CUDA_HOME=/usr/local/cuda-13.0
export CUDA_VISIBLE_DEVICES=0
(source experiments/env.sh hybrid && cd ../.. && python experiments/compile.py)
bash experiments/stateful_cuda/build.sh
```

The extension build expects an empty `experiments/build` directory on first use. The stateful kernel defaults to SM 8.6. SM 8.9 builds use `CUDA_SM=89` and `TORCH_CUDA_ARCH_LIST=8.9`. The original training preflight for the eight-layer comparison and ablation checks the 3090 Ti explicitly. Control transfer uses the pinned upstream INTACT code. The local SADL implementation and LeWM modules include their MIT notices in [SADL-LICENSE](SADL-LICENSE) and [phase2/LEWM-LICENSE](phase2/LEWM-LICENSE).

## Data preparation

Use the original [PushT revision](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/655cd446b9929369d7d406001da85c15d1457850) and [TwoRoom revision](https://huggingface.co/datasets/quentinll/lewm-tworooms/tree/6903a2de048b13819d812da0b4dd661290bc01e4). The compressed SHA-256 values are `7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318` and `494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca`. Put the decompressed files at `experiments/phase2/data/pusht_expert_train.h5` and `experiments/data/tworoom.h5`. The transfer probe also reads `experiments/data/source.json` with the TwoRoom revision in the `sha` field. Build the lossless caches once with enough space for both raw datasets and caches.

```bash
(source experiments/env.sh hybrid && python ../phase2/push_data.py && python ../cache.py && python ../prepare.py)
```

Preparation verifies the reference split and regenerates the 111 fixed simulator cases. No dataset frames, source trajectories, optimizer checkpoints or local service credentials are distributed.

## Independent reproduction

The following jobs require a free GPU. Complete them in order. The stand-alone runner uses the same trainers and accepts only committed progress on resume. CPU checks also require the compiled libraries. Production services use separate installation-specific scheduling. The gate modules document that protocol. Do not start these examples in a running service directory.

```bash
(source experiments/env.sh hybrid && CUDA_VISIBLE_DEVICES='' python accept_three.py && python ../standalone.py)
(source experiments/env.sh diagnostics && python ../standalone.py)
(source experiments/env.sh ablation && CUDA_VISIBLE_DEVICES='' python accept_abc.py && python ../standalone.py)
(source experiments/env.sh length && export CUDA_VISIBLE_DEVICES='' && python fixture.py && python accept_length.py cpu && python long_paths.py)
(source experiments/env.sh length && python ../standalone.py)
```

The stand-alone length stage runs both training lengths sequentially and reuses the whole-episode models. The example has no remote worker configured. The optional queue supervisor uses environment variables `PUSHT_SSH_TARGET` and `PUSHT_REMOTE_ROOT` only when explicitly configured. Checkpoints include source and binary fingerprints. A fresh build should start fresh runs. File paths and entry points in this export are portable adaptations of the private installation. The full GPU reproduction from the exported tree has not been run independently.

Standalone acceptance programs use their respective stage directories. For example, run `python experiments/length/test_handoff.py` for a scheduler fixture or `(source experiments/env.sh stateful_cuda && python validation_scan.py)` for numerical checks. The paired training report is based on full validation windows. The frozen probes use a separate fixed subset of long trajectories and a linear readout trained on the training split.
