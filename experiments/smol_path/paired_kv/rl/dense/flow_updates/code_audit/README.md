# PushT policy update audit

[Formal paired results](../PROGRESS.md) · [Protocol](../README.md) · [Previous credit analysis](../../credit_audit/README.md)

The B and C replay losses improve mostly on actions replaced at the next decision. Their error on the executed part increases on a fixed batch. D already scores only executed actions and loses even more closed-loop successes. Restoring most of the action expert to the SFT checkpoint recovers the aggregate success count in a separate diagnostic for all three methods. These observations call for two different controls.

![Paired simulator results and flow errors by position](audit.png)

## Scope and reference

The audited training version is `f6ed86fa53f23f6515a1a9ecc5908461d288c273cb1774915e3537bbeb707175`. The published collector, learner, checkpoint handler, replay and per-draw code matched the running files. The private model loader uses a pinned native flow implementation. The public [model adapter](../../../../models.py) has a different asset loader. The GPU checks used the training implementation.

All 12 fits completed 96 rounds. A separate archive readback passed for 1,152 batches, 36,864 exploration episodes and 6,000 closed-loop evaluations. At round 96 the two-seed success rates on the reused reserved starts were as follows. Each column has 100 paired starts per seed. The two action-noise streams share the training starts and initial flow noise. D names both a method and one of the streams.

| Method | D stream | Drep stream |
|---|---:|---:|
| SFT at 40k | 43.5% | 43.5% |
| B · equally weighted successes | 25.0% | 25.5% |
| C · positive group weights | 25.0% | 26.5% |
| D · per-draw clipping | 19.5% | 13.0% |
| Earlier FPO with averaged scores | 20.0% | 19.0% |

Formal evaluation removes extra exploration jitter. The earlier experiments also used these reserved starts. See the [paired intervals](../PROGRESS.md#reserved-starts--round-96). B and C have neither a critic nor GAE, so those mechanisms alone cannot explain the shared regression.

## Replay targets and the 8-step boundary

[Collection](../../../collect.py) predicts 50 commands and executes up to eight with independent Gaussian jitter. [Replay](../replay.py) takes a target window of up to 50 executed commands from that trajectory, including commands generated after later observations and new noise draws. The trajectory indexing and terminal masks are correct. The later targets are legitimate demonstrations of feedback behavior, but can be difficult to predict from the initial frame. Across all rounds, after trajectory weighting and terminal masking, positions 9–50 account for **76.67% of B and 76.94% of C replay weight**, including both online and historical successes. They account for 38.33% and 38.47% of the total objective weight once demonstrations are included.

On an RTX 3090 Ti we restored the actual 40k Hybrid parent and the three round-96 models for seed 1000, D stream. We scored the same inputs with identical interpolation times and noise across models. The ten successes in their shared first batch contributed 2,262 prefix and 10,561 later positions, counting overlapping windows. The demonstration probe uses 2,048 sampled training frames. Each entry is mean squared flow-velocity error per valid coordinate. These are training-distribution probes. They do not estimate success probability.

| Model | Demo, all | Replay, all | Replay 1–8 | Replay 9–50 | Jitter removed 1–8 | Jitter removed 9–50 |
|---|---:|---:|---:|---:|---:|---:|
| SFT | .0531 | .7297 | .0633 | .8724 | .0436 | .8574 |
| B | .0768 | .4844 | .0738 | .5724 | .0577 | .5593 |
| C | .0771 | .4907 | .0750 | .5798 | .0589 | .5666 |
| D | .0836 | .8813 | .2451 | 1.0176 | .2245 | 1.0015 |

Removing jitter replaces the target with the archived mean at each decision while retaining the visited states. Recomputing **one** SFT plan from the original decision and its noise instead gives .0439 and .0834 for the same positions. Its coordinate RMS distance from the stitched, jitter-free trajectory is 0.46 and 51.93 simulator units respectively. That second distance includes the effects of subsequent feedback and resampling. The unexecuted plan is a consistency probe, not ground truth.

Splitting the first B update before clipping with the original full-window denominator gives online gradient norms of **0.0624 for 1–8 and 0.9735 for 9–50**, with cosine 0.020. The demonstration term is 0.1522. This calculation includes the respective 25% and 50% weights and excludes the historical term. It measures one batch before AdamW, so the ratio cannot be interpreted as a ratio of parameter movement. The same trend appears in the four-fit pass-two means from rounds 1–8 to 89–96. B's combined loss drops from .3466 to .3006 as its demo loss rises from .0542 to .0753. C moves from .3619 to .3064 and .0542 to .0752 respectively.

## Which parameter changes affect the simulator?

The frozen modules received no gradients in the update replay. The expert includes 129 native BF16 tensors (96,607,440 parameters) and 26 FP32 tensors (3,273,552 parameters, including cross-attention K/V and projections). RL uses new FP32 master weights and AdamW moments. Gradients reach the native parameters before [copying and clipping](../../../rl_policy.py). On 64 fixed decision inputs with eight valid commands, the first eight XY commands moved by 6.30, 6.23 and 15.53 simulator units RMS per coordinate for B, C and D versus the parent. Restoring the 129 tensors reduces those distances to 1.56, 1.54 and 2.82.

We then used 64 additional starts (93300–93363), one seed and stream, one batch of 64, the same five-phase [simulator loop](../../ablation/cadence.py) and a common standard-normal flow bank of shape 38×64×50×32 seeded at 93300. No extra jitter was used. All eight evaluations matched initial observations and full noise hashes. Success requires coverage strictly above 95% within 300 actions. SFT won **27/64**. Each restoration below changes only the indicated tensors in memory. Confidence intervals use 20,000 paired resamples of starts with seed 20270101. They do not cover variation across training seeds or selection of these diagnostics.

| Round-96 model | Restored from SFT | Original wins | Restored wins | Gained / lost vs original | Difference in points [95%] |
|---|---|---:|---:|---:|---:|
| B | 129 tensors | 19 | 28 | 16 / 7 | +14.1 [0.0, 28.1] |
| C | 129 tensors | 15 | 27 | 18 / 6 | +18.8 [4.7, 32.8] |
| D | 129 tensors | 11 | 28 | 23 / 6 | +26.6 [10.9, 42.2] |
| D | 26 tensors | 11 | 16 | 13 / 8 | +7.8 [−6.3, 21.9] |

These swaps change module identity and parameter count together with native dtype. They cannot diagnose BF16 rounding in isolation. Restoring weights after training also differs from freezing them during training. Relative to SFT the restored D policy gained 14 wins and lost 13. Similar counts can conceal different behaviors.

## Remaining implementation checks

* [Independent ledger reconstruction](ledger_check.py) checked all sidecar hashes, draw pairing, terminal masks, wins, demo IDs, source masses and B/C selection. For each valid D decision we evaluated the triangular sum of TD residuals with λ = .95, using binary success and the saved shifted value. Maximum errors were 1.49e-6 for normalized advantage and 2.96e-7 for the value target. The maximum absolute error of total shaped return plus initial potential versus terminal success was below 4e-16. Potential differences redistribute credit at γ = 1. Advantages can still disagree with local progress. Among 208,641 nonterminal decisions with absolute reward above .001, 89,751 had an opposite-signed advantage.
* Replaying D rounds 1 and 96 and ten fixed plus ten reserved evaluation episodes reproduced archived simulator states, images and success flags for these 84 episodes. We checked the parent, three final model digests and optimizer counters and replayed two update passes per method in isolation. The first D score ratio was one before updating. The first output projection update matched an independent AdamW calculation to within 1e-7. GPU generations can draw different random arrays from an identical seed. The controls use archived rollout noise and locally paired probes. They do not require identical cross-device optimizer trajectories.
* On 1,122 active decisions after the first D step, no per-draw flow proxy ratio was outside [0.8, 1.2]. With the same initial flow noise and matched additive jitter, **4.90%** of conditional Gaussian likelihood ratios fell outside that interval. For a valid prefix, this diagnostic subtracts the two squared residual sums and divides by twice the jitter variance, with a minus sign. Conditional KL averaged .0051 per decision. This likelihood conditions on the sampled flow noise. It differs from the marginal policy and the [per-draw objective](../improve.py). Low proxy clipping gives limited evidence about the executed policy. Gradient norm clipping occurred on 767/768 passes each for B and C and 768/768 for D.
* Joint and cached XY velocity matched exactly for the 64 decision probes on all four models. Changing the future 42 time positions left the first eight unchanged. The **channel** padding has a separate mismatch. Training uses zero clean targets outside XY and supervises XY alone. The other 30 output rows have zero direct gradient, yet the sampler integrates all 32 coordinates. At the last denoising input the padded RMS is 1.05–1.06 versus about .10 along the training interpolation. Setting those channels to the training interpolation `t * initial_noise` changes XY by 1.33, 1.21, 1.21 and 2.27 simulator units RMS for SFT, B, C and D. This behavior predates RL. Its causal impact on success is untested.

## Next controlled tests

Start with a demonstration-only continuation using the same new optimizer, draws and number of updates. Separately restrict only the replay loss to commands executed before replanning, retain 50-step demonstration supervision and normalize each valid prefix. Compare full expert updates with updates restricted to the smaller parameter group in a separate factor. For D, monitor same-input action drift relative to SFT and the conditional ratio alongside the proxy. Test channel padding independently on both SFT and RL. No intervention has been deployed.

## Reproduction

The CPU test uses NumPy. Point the ledger script at a private archive containing rl3 and rl6. The GPU script requires the pinned training environment, its original model assets, the paired KV modules, rl_v2, rl_v3/dense, rl_v4, rl_v6 and the sibling credit_audit directory on PYTHONPATH. It reproduces the split online gradients and fixed-input table. The other interventions above were run separately. No weights or episode records are distributed.

```sh
python -B test_ledger_check.py
python -B ledger_check.py "$FRESH"
python -B target_check.py "$FRESH"
```
