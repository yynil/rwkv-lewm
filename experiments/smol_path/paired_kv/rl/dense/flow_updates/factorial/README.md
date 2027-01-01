# PushT · What changes when the policy learns from successful rollouts?

[Progress and curves](PROGRESS.md) · [Update audit](../code_audit/README.md) · [Frozen SFT controls](../../../../readout_sft/README.md) · [40k policy comparison](../../../../STUDY40_PROGRESS.md)

Two results from the earlier audit motivated this test. Targets after the next replanning event carried 76.67% of the replay weight in the success arm. Restoring the expert body after training also changed simulator outcomes. Neither observation determines what happens if the body stays fixed throughout training or if the replay target stops at the first decision boundary.

## Replay experiment

Start each cell independently from the original 40k Hybrid checkpoint for its training seed. The ongoing SFT readout study determines when this experiment can start. Its results do not select a parent. The objective is [success-filtered conditional flow matching](../replay.py) throughout. The reward selects genuine successes. No critic, GAE, PPO ratios or shaped rewards enter the gradient.

| Cell | Updated parameters | Online and historical targets | Demonstration targets |
| --- | --- | --- | --- |
| Full 50 | All 99,880,992 policy parameters | Up to 50 executed actions | Up to 50 |
| Frozen 50 | 3,273,552 projection parameters | Up to 50 | Up to 50 |
| Full 8 | All 99,880,992 policy parameters | Only the first decision, up to eight | Up to 50 |
| Frozen 8 | 3,273,552 projection parameters | Only the first decision, up to eight | Up to 50 |

The frozen set contains 129 BF16 expert tensors. The remaining 26 tensors cover state, action, time and alternating K/V projections. Both paths use the same BF16 graph. Hooks discard gradients on frozen leaves before clipping. Those tensors have no optimizer slots and their checkpoint values must match the parent exactly. This estimates the effect of the parameter subset under the existing gradient norm limit. It does not separate dtype, module identity and parameter count.

Every policy predicts 50 actions and executes at most eight before replanning. The short target uses the executed first eight commands, or fewer on termination. It clamps the remaining input to the last valid command, masks its loss and divides by the number of valid coordinates. Later feedback commands cannot leak through the training input. The original replay stride is eight for live trajectories and 40 for archived trajectories. The prefix comparison also changes which historical positions receive supervision. The two window lengths have different loss scales.

All cells use a frozen visual tower, connector and Hybrid world model. Each optimizer pass gives demonstrations half the mass, current successes one quarter and archived successes one quarter. If a source has no successes, its share returns to demonstrations. All exploration episodes, including failures, are archived. Clean evaluations are excluded from replay.

* Each cell uses two training seeds (1000 and 2000) and two exploration streams (D and Drep). Each fit has 96 rounds of 32 episodes, two AdamW passes per round, learning rate 5e−7 and gradient norm limit 1.
* The four cells run sequentially. Within a cell each GPU owns a complete fit. The run checks the parent, starts, flow draws, additive perturbations, demonstration IDs, archive digests and first trajectories. Later online trajectories can diverge with the policy.
* The primary comparison is at round 96 on the reserved panel. Fixed panels also run at 24, 48, 72 and 96. The report estimates both one-factor effects, the combined effect and the interaction (Frozen 8 − Full 8 − Frozen 50 + Full 50). Each stream is reported separately.

## E · Fine-tuning the visual tower during SFT

Compare E with [readout A](../../../../readout_sft/README.md) at matching updates. Both use the direct visual grid plus per-layer Hybrid outputs and the same residual adapter. E also updates the 86,433,024 vision parameters, for 186,350,880 trainable parameters. The connector and world model stay fixed. Policy gradients reach the active image tower through the current visual branch. The world-model query and history remain detached. A positive effect could come from better direct features, changes to the world inputs or both.

E runs after replay. Each seed starts from A's original initialization and trains for 40,000 updates on 25,650 frames from 206 demonstrations. Batch size is 32. The initial schedule uses 1,000 warmup steps with peak 1e−4. The continuation at 20k preserves optimizer state and uses a 500-step warmup to 2e−5. Input order, flow samples, masks and learning rate are checked against A. The 20k point is the comparison to the external fine-tuning budget and 40k is the planned endpoint.

A uses cached features. E re-encodes RGB at 512 pixels with the current tower for every sampled observation and its causal five-phase history. Each seed has one optimizer GPU and one history replica refreshed after parameter changes. The initial live grid and history are compared to the frozen cache before training. Different batch layouts and hardware can produce BF16 differences. The two data paths are not bit-identical.

The [controlled SmolVLA study, Tables 2 and 3](https://arxiv.org/html/2612.05650v1) reports 68% ± 5% with the vision encoder and action expert trained for 20k steps, and 45% ± 6% with frozen vision at 40k. E tests the Hybrid architecture under a similar trainable-parameter budget. The two training seeds, backbone, continuation schedule and execution environment differ from that study.

## Evaluation and recovery

Each clean panel uses the same 100 starts (1000–1099 fixed, 73000–73099 reserved), matched flow noise, a 300-action budget and no exploration jitter. Reserved starts were used in earlier studies. SFT runs the fixed panel every 5k steps and the reserved panel at 20k and 40k. Success requires coverage strictly above 95%. Report both the fraction reaching 90% and the conversion among those who do. A paired conditional comparison uses only episodes where every compared policy reaches 90%. These subsets depend on the policy. Overall success remains the primary endpoint.

A stall requires 24 consecutive actions at or above 90% with stationary object pose. A slip records a drop below 90% after first reaching it. Intervals use 20,000 paired resamples of the 100 starting scenes, keeping both training seeds together. They describe scene uncertainty conditional on the two fits. The multiple contrasts are exploratory.

Checkpoints pass a reload and digest check before atomic replacement. The replay fits retain round 1, then update the recovery point every 12 rounds and retain evaluation snapshots. E saves after step 2, at epoch boundaries and at evaluation steps. Evaluation blocks, trajectories and optimization evidence remain private. A complete run requires 49,152 exploration episodes, 8,000 clean replay evaluations, 80,000 E updates and 2,000 E evaluations.

## Acceptance and code layout

On one RTX 3090 Ti, a real 32-episode batch with 8,862 executed actions and ten successes reproduced the previous B policy digest after two passes. The two frozen variants changed zero body weights. Full and frozen runs had equal first-pass loss within each horizon. All variants restored optimizer state. The E test updated the tower, restored and replayed step two, and checked a block of ten simulator trajectories. The two initial live histories differed from the frozen cache by 0.71% and 0.70% relative L2. The grid differences were 1.24% and 1.25%. The history replica was tested on one physical device. Its cross-device check runs during E startup. These are pipeline checks only.

The worker and verification files mirror the experiment source. They depend on the pinned [paired KV](../../../../README.md), [readout](../../../../readout_sft), [success replay](../), [cadence](../../ablation) and [reward](../../) modules in the training environment. The private run tree places them under sibling directories named rl_v7, readout_v2, rl_v6, rl_v4, rl_v3/dense, rl_v2, kv_v1, study_v2 and periods_v1. The public acceptance file contains only the two model digests needed by the reporting code. The host supervisor, dataset and execution records stay private.

With the listed modules on the Python path, run the CPU checks and regenerate the aggregate report from a local copy of the verified receipts.

```bash
python -B test_factors.py
python -B report7.py "$RECEIPTS" "$OUTPUT" "$CODE_DIGEST"
```
