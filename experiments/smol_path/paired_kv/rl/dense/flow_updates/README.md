# PushT · Learning from successful trajectories

[Live paired results](PROGRESS.md) · [Fixed-period controls](../ablation/PROGRESS.md) · [Frozen Hybrid SFT](../../../readout_sft/README.md)

Can the Hybrid action expert learn from its own successful rollouts while retaining the behaviors it learned from demonstrations? The primary evaluation uses clean closed-loop success at round 96 on the reserved panel. We report each training seed and each action-jitter stream separately.

## Comparisons

| Arm | Data used in the update | Credit and training objective |
| --- | --- | --- |
| A | Archived Hybrid SFT at step 40,000 | Frozen reference, no RL |
| B | Demonstrations plus successful online and archived rollouts | Uniform mass across successes within each source, supervised conditional flow matching |
| C | Same data sources as B | Positive group-relative success weights, supervised conditional flow matching |
| D | Fresh on-policy rollouts | FPO with a separate ratio for each of four flow probes, PPO clipping, the original dense critic and GAE λ = 0.95 |

B runs first, C follows and D runs last. Every arm starts independently from the same seed-specific A checkpoint. D and Drep in the **stream** column are the two historical exploration streams. They differ in action jitter. Each arm uses four workers for both streams and seeds 1000 and 2000. Each run uses 96 rounds of 32 complete episodes, two optimizer passes per round, actor learning rate 5e−7, gradient norm limit 1, frozen image encoder, connector and Hybrid, and the same 99,880,992 trainable policy parameters. The expert predicts 50 commands and executes up to eight per decision. Training uses ten flow integration steps and a 300-action limit.

The **B versus C** comparison isolates the weight rule under a shared sampling protocol. **D versus the archived dense λ = 0.95 FPO** isolates per-draw clipping. B or C versus D compares whole update methods. It cannot identify the separate causal effects of the critic and GAE. The [time calibration and local GAE study](../clock_gae/README.md) was cancelled before training.

## Positive replay

Each training round pairs eight starts with four rollouts per start. Within each source, B uses a binary success indicator. C takes the positive part of that indicator minus the mean success of the four trials. A success when only one of four succeeds gets three times the raw weight of a success when three of four succeed. A tied group has zero relative weight. Each source normalizes trajectory weights to one, then distributes each trajectory's mass evenly across its decision windows. Failed trajectories have zero imitation weight. Success requires the simulator's first crossing above 95% coverage.

- Original demonstrations receive half of the loss. Each pass uses 16 batches of 32 windows drawn from 25,650 training frames in 206 demonstrations. The sample indices and conditional flow matching draws are paired across B and C.
- Fresh rollouts receive one quarter. The training target starts at the decision and uses up to 50 **actually executed** commands, including future replans. Each window starts on an eight-action boundary. A repeated terminal command pads the input and the loss masks the padding.
- Archived training rollouts receive one quarter. Each batch uses the same round, seed and jitter stream from the [dense runs](../README.md). The frozen tower and world model reconstruct causal features from RGB, measured positions and past commands. A 40-action stride aligns the eight-action decisions and five-action world updates. The first batch checks these features against the live policy. Live and archived rollouts coincide at initialization, so their counts do not measure independent data.
- When a source has no qualifying trajectories its share goes to demonstrations. Neither fixed nor reserved evaluation trajectories enter the updates. B and C instantiate no value head, call no GAE routine and apply no negative imitation weights. Dense rewards are retained for auditing only. Positive weighting still credits earlier actions in a successful trajectory, including potentially inefficient actions.

D uses the [per-sample ratio in FPO++](https://arxiv.org/html/2602.02481v1#S3.SS2) with the PPO clip rule used in the manipulation ablation. It shares the previous critic, potential shaping, flow probes and executed-prefix mask. For each probe, compute the exponential of the old minus new half-squared flow error, clip the surrogate separately and average over probes. The two versions have the same first on-policy gradient at ratio one. Later passes may diverge. D keeps the original clip width 0.2 and four draws to isolate this change. It does not use the asymmetric trust region.

## Evaluation and recovery

Use 100 fixed starts (1000–1099) at rounds 24, 48, 72 and 96, plus 100 reserved starts (73000–73099) at round 96. Earlier studies used these reserved starts. All arms use identical simulator starts and base flow noise without added action jitter during evaluation. Report peak coverage, success after reaching 90%, slips back below 90%, 24-action stalls, and retained, lost and new wins relative to A. Conditional paired contrasts use only jointly eligible starts. Confidence intervals resample the 100 shared starts jointly across both seeds. With two training seeds these intervals do not quantify training-seed uncertainty.

The [worker](train_flows.py) reuses the [existing trainer](../fit.py), [collector](../explore.py), [atomic checkpoints](../../rl_state.py) and [evaluator](../ablation/cadence.py). The trainer archives every exploration before updating. It saves after round 1 and every 12 rounds, reloads the first checkpoint into a separate optimizer, and retains each evaluation checkpoint. Uncommitted data are preserved during recovery. The [audit](control/inspect_run.py) independently reopens trajectories, targets, optimizer state and evaluation archives. Total planned work is 1,152 training batches, 36,864 new exploration trajectories and 6,000 evaluation episodes.

Run `PYTHONPATH=..:../ablation:../.. python -B test_flows.py` here with NumPy and PyTorch. These tests cover weighting, ties, suffix masking, first-gradient equivalence and independent clipping. Separate local GPU smoke tests exercised the original Hybrid, real demonstration features, controlled short inputs, backward updates and atomic checkpoint restore for all three methods. They do not measure success. The training worker requires the existing private runtime and cached assets. Only source code and aggregate results are published.
