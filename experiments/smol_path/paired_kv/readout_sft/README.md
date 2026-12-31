# PushT SFT with four frozen world model inputs

This four-arm SFT study follows [the three flow update experiments](../rl/dense/flow_updates/PROGRESS.md) and their independent archive audit. The input-route labels here describe a separate experiment.

[Live progress and curves](PROGRESS.md) · [Prior inference masks](../path_ablation/README.md) · [40k schedule](../STUDY40.md)

Can a newly trained SmolVLA action expert control PushT from the final Hybrid dynamics output alone? Does giving the expert a second view of the current observation through the learned world projector help? The earlier mask experiment measured dependence in a policy trained with both input paths. Here each expert can adapt to its own inputs during supervised training.

## What reaches the action expert

| Arm | Direct connector grid | Information from the world model | Routing at the 16 K/V layers |
| --- | --- | --- | --- |
| A | Yes | All 16 residual outputs | Each depth receives the corresponding world output plus the original tokens |
| B | No | Final H | The same final representation conditions every depth |
| C | No | Final H and current Z | Half of each region’s spatial positions carry H and half carry Z |
| D | No | All 16 residual outputs | Each depth receives the corresponding world output |

All four retain the same fixed instruction, measured pusher XY, attention masks, position indices, 64 spatial slots, 48 text positions including padding, one state position and pretrained K/V projections. The frozen visual tower and connector produce observations for the world model in every arm. B, C and D zero the direct image embedding and replace its image-dependent RMS multiplier with one constant estimated from the first 256 training grids. Neither pixels nor current image amplitudes reach those expert inputs directly.

**H** is the final 192-dimensional Hybrid dynamics output after normalization. The dynamics read the current observation and the causal history with five zero physical displacements. The query discards the returned state. Actual past displacements alone advance the five interleaved histories. The symbol H here differs from the earlier encoder diagnostic and the recurrent state matrices.

**Z** is the 192-dimensional current observation after the frozen world encoder and projector. H already depends on Z. In C the expert gets explicit access to Z as well. Both branches go through the world model. C replaces two of the four H positions in each region with Z. The comparison therefore measures this particular fixed-budget routing choice. The 49 nonvisual positions in B and C receive pooled H.

## Pairing and training

- Start eight fresh SFT fits from the same [released expert](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) and prior frozen Hybrid weights. No PushT policy checkpoint, RL update, reward, critic, future frame or target action conditions the backbone. The demonstration action is the supervised flow target.
- Use the same zero-initialized 192 × 192 residual adapter in each arm before the frozen [spatial projection](../layer_kv.py). Each fit updates 99,917,856 parameters, including 36,864 in this adapter. A matches the earlier full input route at initialization and is retrained with the adapter for this study. Its results can differ from the archived 40k policy.
- Train four independent fits per wave, one per GPU, using seed 1000 followed by 2000. Each fit uses 206 demonstrations, 25,650 frames, batch 32, 40,000 updates, 50-action targets, mixed BF16 and FP32, AdamW with betas 0.9 and 0.95, weight decay 1e-10 and a gradient norm cap of 10.
- Warm up for 1,000 updates toward 1e-4 and follow the existing cosine schedule to 2.5e-6 by 20k. Preserve moments and the data stream. Ramp over 500 more updates to 2e-5 and decay to 2.5e-6 by 40k.
- Compare the cumulative sample, flow-noise, time and validity-mask hash, update count and LR at all 850 logging boundaries against the archived schedule for that seed. Verify identical initialization and both frozen modules. A mismatch stops the run.
- Verify the second update by replaying it from disk. Save model, moments, RNG states and stream history atomically at step two, each completed pass and each evaluation boundary. Retain every 5k checkpoint and resume from the last committed checkpoint on interruption.

## Closed-loop endpoints

Run 100 fixed starts (1000–1099) every 5k updates. After both waves finish, evaluate the 20k and 40k checkpoints on 100 reserved starts (73000–73099). Prior experiments used these scenes. They are held out during this comparison. Total planned work is 320,000 updates, 64 retained checkpoints and 8,000 closed-loop episodes.

Every decision uses ten flow integration steps and predicts 50 actions. Execute eight and replan, up to 300 physical actions. Check scene and noise identities against the same archived panels, including the remaining noise draws after early termination. Each block of ten episodes has an immutable archive and receipt. Independent checks decode the trajectories and recompute outcomes.

The main endpoint is **40k reserved-start success**, with peak coverage alongside it. Report B−A and C−A for the two reduced inputs, C−B for explicit Z, D−A for direct vision with layer outputs, and B−D and C−D for the choice of world representation. Report each seed and resample starts jointly across both seeds for paired 95% intervals. Two seeds cannot establish stability across arbitrary training runs. Loss and clipping are diagnostics.

Success requires coverage above 95%. Count wins among episodes reaching at least 90%, slips back below 90%, and periods of 24 actions with the block stationary while coverage stays at least 90%. The stall denominator counts scenes that first reach 90% by action 276. Different policies may qualify on different scenes. The paired win, loss and gain comparisons use the full panel.

## Verification and reuse

Run `python test_readouts.py` with PyTorch for CPU tests of input routing, scale leakage, gradients and stream validation. [GPU acceptance](accept_readouts.py) uses real cached demonstrations and the simulator. On a local 3090 Ti all eight arm and seed pairs passed two-update replay. Cache versus online query relative error was below 0.00043 on the checked histories. All four arms ran ten paired starts. B also completed a 100-start interruption and archive-readback test. These are engineering checks on two-update weights and are excluded from formal results.

[Routing](readouts.py), [training](fit_readouts.py), [protocol](protocol.py), [worker](run_readouts.py), [audit](control/inspect_run.py) and [reporting](report6.py) use the existing [paired trainer](../study20.py) and [closed-loop runner](../rl/dense/ablation/cadence.py). The worker and audit target the experiment runtime. They require the local model loader, frozen weights, feature caches, original pairing receipts and staged run layout. The public checkout alone supports the CPU tests. The host supervisor, source data, per-episode archives and model files remain private.
