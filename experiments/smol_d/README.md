# PushT · D · Full SmolVLA vision fine-tuning

D starts from the same [SmolVLA base visual tensors](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) as [the frozen control](../smol_hybrid/README.md). It reuses the Hybrid JEPA trainer, continuous simulator trajectories and Flow actor. No weights or optimizer states are carried over from that control. The 197 visual parameter tensors contain 86,433,024 parameters. The language model, connector and SmolVLA action expert are absent.

| Stage | Trainable modules | Parameters |
|---|---|---:|
| World | Visual tower, spatial adapter, projections, action encoder, Hybrid dynamics and INTACT | 104,204,354 |
| SFT | Visual tower and gated Flow policy | 94,995,393 |
| PPO | Flow actor plus a separate training critic | 8,562,369 in the actor |

The deployed model has 112,766,723 parameters including the tower once. The visual learning rate is an experimental choice. D uses BF16 autocast with FP32 trainable weights. The frozen control used BF16 tower weights and cached pooled outputs. Small forward differences can therefore exist at initialization.

## World model

All four runs start from the shared base model initialization and trajectory order (3072). Seeds 1000, 2000, 3000 and 4000 vary adapter initialization, dropout and policy sampling. Use 1,536 continuous training paths, 128 sequences per batch and 264 updates. Epochs 1–3, 4–6 and 7–10 train with lengths 64, 128 and 256 respectively. Each world transition spans five primitive actions. Keep full BPTT inside each segment and reset state between independent segments. Use RRRLRRRL with local window three. The latent prediction objective includes a one-step MSE and 0.05 times each rollout MSE at 4, 8, 16, 32 and 64. SIGReg uses 0.015, SADL uses 0.01 once and the INTACT terms use 0.1 and 0.05.

The trainer reads RGB, rescales to 512 pixels and pools the 32×32 patch map into 4×4 spatial cells. It recomputes vision in chunks of 16 after the complete batch has supplied the BN and regularizer statistics. Gradients flow through the final target and both sides of the connected recurrent segments. AdamW uses 1e-5 for every visual layer, 5e-5 for the remaining model and global gradient clipping at 1. The first update of each epoch checks that all 197 visual tensors change. Each checkpoint includes weights, optimizer, random states, SIGReg stream and cursor.

Each epoch evaluates 111 held-out paths of length 512 with raw BN and BN calibrated using 8,192 training transitions. Metrics include H/Z spectra, one-step prediction with observed inputs, persistence, swapped action histories, recursive prediction from the first frame, and a static baseline. The simulator feedback actions can reveal state. Compare the first two epochs to the matching completed epochs of the paused frozen run. Compare latent errors relative to the corresponding baselines because latent scale can vary.

## Policy and control

Use the train-only calibrated epoch 10. SFT samples 32 queries for each of 20,000 updates from all 25,650 frames in 206 PushT demonstrations. For each query, reconstruct its entire causal stride-five history within the episode. The current visual weights encode all distinct frames in the batch. The fixed world model propagates gradients back to the visual inputs. Each optimization step updates the entire visual tower and the actor. The visual learning rate starts at 1e-6 and peaks at 1e-5. The actor peaks at 3e-4. The joint EMA checkpoint includes both modules.

After SFT, test the joint EMA, freeze the adapted visual features and world model, then run 96 iterations of direct Flow PPO. Regenerate the PPO demonstration features from the final SFT tower. Eight targets are predicted and five are executed. Test both stages on the same 100 simulator starts under clean, dim, partial-shadow and noisy images. The success threshold is strictly above 95% overlap within 300 actions. The external 68% reference uses a different pretraining and control protocol.

## Reproduction

Prepare the dependencies, pinned private assets and data links in [smol_hybrid](../smol_hybrid/README.md). Skip frozen feature extraction. Activate the [curriculum environment](../curriculum) and prepend this directory, the sibling smol_hybrid directory and its v3, v2 and deps links to PYTHONPATH. Set one visible CUDA device per process. Keep the four ranks in separate processes. From here run the following commands with RANK set to 0, 1, 2 or 3.

```bash
python -B verify_d.py
python -B test_policy_d.py
python -B training.py "$RANK"
python -B policy_d.py "$RANK"
```

The first two commands use disposable weights and temporary checkpoints. The last two resume from the individual seed directory in runs. Use `python -B report_d.py runs OUTPUT` to regenerate the curves and aggregate summary.
