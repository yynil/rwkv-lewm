# PushT 64 → 128 → 256 · continuous dynamics

This run compares Full Attention, RWKV-v7 and Hybrid (RRRLRRRL, local window 3). All three start from the existing shared initialization procedure, with seed 3072 and identical weights for corresponding layer types at each depth. No prior checkpoint initializes training. The 10 epochs share one optimizer history per arm.

Track the [paired results](../../docs/pusht-curriculum/README.md). The public service templates assume a virtual environment in `.venv` and the plotting environment from the base setup.

## Data and schedule

This experiment uses the original LeWM PushT HDF5 revision `655cd446b9929369d7d406001da85c15d1457850` to supply start states, the existing family split, normalization and held-out expert comparisons. The added simulator data are generated with the same exploration logic as the length study, with separate random seeds. One transition contains five relative controls. A single reset starts each continuous trajectory. Reject termination, invalid coordinates, insufficient motion or lack of contact. Replay the accepted simulator trace with rendering, verify equality of actions, physical states and contacts and save lossless 224-pixel images. Atomic manifests record all accepted seeds, retries and hashes.

| Split | Disjoint start families | Trajectories | Steps each | World transitions | Simulator actions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 148 | 1536 | 256 | 393216 | 1966080 |
| Held out | 37 | 111 | 512 | 56832 | 284160 |

The training epochs visit all 393216 transitions. First use four disjoint segments per training path, then two, then one. Neighbouring segments share the boundary image. Each segment starts with empty memory. Within it all recurrent matrices, shifts and KV states carry gradients. All three arms receive the same ordered windows, executed actions and rollout offsets. A new seed is not introduced at stage boundaries.

| Epochs | Length | Trajectories per batch | Paired updates per epoch | Cumulative updates |
| --- | ---: | ---: | ---: | ---: |
| 1–3 | 64 | 128 | 48 | 144 |
| 4–6 | 128 | 128 | 24 | 216 |
| 7–10 | 256 | 128 | 12 | 264 |

## Optimization

Reuse the existing ViT-Tiny, eight-layer dynamics, fused CUDA x070 scan, CLS recomputation in chunks of 64, FP32 master parameters, BF16 autocast, AdamW (constant 0.00005, betas 0.9/0.95, decay 0.001) and gradient clipping at 1. Prediction and projector BN update once per paired arm on the full batch. SIGReg 0.015 retains all 128 rows per time point and one independent, identically seeded projection stream per arm (49317). SADL 0.01 is applied once across all valid frames. INTACT uses local and goal losses at 0.1 and 0.05. The action encoder and recurrent state used by the actor only see already executed actions.

The main prediction MSE supervises every one-step transition. For each batch, sample a common legal starting index in [0,T−64]. Process its observed prefix, then use the starting latent and subsequent actions to roll the model forward without supplying future observations. Add 0.05 times each MSE at horizons 4, 8, 16, 32 and 64. Target gradients are retained. The auxiliary prediction head uses the prior running BN buffers. The full training projector still uses joint batch statistics. This branch is not a held-out forecasting metric.

Trajectory tiling and activation recomputation reduce memory. The two halves of teacher-forced dynamics are connected in one autograd graph per tile. The readout is replayed with the original dropout RNG and full-batch cotangent. The eight-step checkpoints on the auxiliary branch retain both the recurrent state and the predicted latent. One optimizer step covers the entire batch. The first step can have zero boundary gradient because residual gates initialize closed. Check for nonzero gradients again after the first update.

## Evaluation

1. Every epoch evaluates the 396021 original held-out expert windows with raw BN and with BN re-estimated using 8192 transitions from simulator training paths only. Record centered H/Z energy and spectra, streaming and sliding predictions, persistence and shuffled actions. Run 111 calibrated Direct cases per epoch.
2. For each of the three stages and each architecture evaluate the same 111 held-out 512-step paths on one GPU. Fit all linear physical probes on the training bank. Report real-image tracking, next-step prediction, fully recursive latent rollout, static and persistence baselines, shuffled actions, fixed final transition with varying history and the last 16 steps without further images, with and without resetting the context. The report includes the second half (257–512), endpoint 512 and 5000 paired bootstrap replicates over families.
3. On the last stage run paired Direct and CEM on the original 111 expert-derived tasks with at most 50 primitive actions. CEM uses 300 candidates, 30 iterations, 30 elites, five blocks, ten replans and matching initial noise. Compare action ranks with 32 fixed simulator-scored candidates. Separately evaluate Direct against the 512th goal image in each long path, allowing up to 2560 primitive actions. Keep the previous action in both conditions, clearing memory only for the reset control. Record first hits, distances and out-of-bounds failures.

The exploration controller uses physical feedback, so recorded actions can indirectly reveal state. The simulator policy distribution differs from expert demonstrations. A stage contrast includes extra optimization and longer history. Family intervals do not capture seed variance. This protocol uses varying future-image goals and differs from the fixed-target 68% VLA benchmark.

## Execution

Prepare the [base experiments](../README.md) and matching fused extension first. The generator needs no GPU. From the checkout root run the following in a Bash subshell.

```bash
(
  source experiments/curriculum/env.sh
  export CUDA_VISIBLE_DEVICES=''
  python -B -u bank.py
  python -B -u accept_long.py
)
```

User service templates assume a checkout under `~/projects/rwkv-lewm`. Adjust that location before installation. Configure the SSH host alias in a private `peer.env` containing `CURRICULUM_PEER=your-host-alias`. The peer must hold the existing V2 service and receipts. Its training outputs are never changed by this queue. No local project paths, machine addresses, logs, weights, environment files or generated data are needed in Git.

## Independent GPU deployment

The current run uses `rwkv-curriculum-4090.service` on a separate RTX 4090 (SM 8.9) while the earlier length comparison continues on other devices. It checks four completed V2 runs and both 100-start tests per seed because the V2 service requires an empty GPU at every seed transition. It then checks GPU 3 twice for an empty process list, at least 21500 MiB free, utilization at most 10% and at least 35 GiB disk space. The worker acquires the device lock, selects the physical UUID and verifies its architecture. The three arms update sequentially on that single device.

Use the SM 8.9 build on the training host and transfer the original bank intact. Rerun CPU acceptance there before allowing GPU work. The source bank needs exact replay during generation. Cross-host CPU acceptance checks the SHA-256 of every recorded file and repeats the first and last episodes in both splits. Actions and contacts must match exactly. The absolute tolerance on re-simulated physical coordinates is 1e-10 with zero relative tolerance. Training always reads the original files.

The local `rwkv-curriculum-pusht.service` is the earlier single-host alternative and should remain disabled on a mirror. Write the assignment marker `runs/remote-assigned.json` on the mirror only. The mirror service uses the SSH alias in `peer.env` to read progress and reports. It checks the remote checkpoint cursor against the progress file without loading tensors. A connection loss never transfers ownership. The authoritative checkpoint stays on the training host.

GPU acceptance tests paired replay, then a disposable 128 × 256 batch before starting a fresh run. Check `logs/queue.json` and `logs/service.log`. The last paired checkpoint in `runs/paired/last.pt` includes all three model and optimizer states, projection streams, RNG and cursor. Resume via the same user service. A complete paired update is committed atomically. On restart an uncommitted log suffix is archived before replay. The final receipt is `runs/paired/complete.json`. Activation after reboot depends on the user service manager being available.
