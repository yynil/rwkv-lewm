# PushT at the midpoint · SADL + INTACT

**Epoch 5/10 · 585/1,170 updates per model · one training seed (3072)**

At epoch 5 of 10, full-episode RWKV-v7 (I-RSF) reduced one-block MSE by
15.4% relative to predicting no change. Shuffling the last action
block raised its MSE by 19.1%. Both measurements use BatchNorm
statistics estimated on training data. Carrying state through a full
episode lowered MSE by 0.73% compared with evaluating the same
weights on a three-block window.

The Transformer beat persistence with its running BN statistics (MSE ratio
0.891) and fell behind after calibration (1.730). The choice of BN statistics
matters when comparing backbones.

Why combine these objectives? SIGReg acts on projected latents (Z). A useful
Z distribution can coexist with low variation in the upstream encoder (H).
SADL penalizes a shortfall in H capacity relative to demand estimated from Z.
The INTACT head adds a separate test of whether the model can turn a desired
latent change into an action. It conditions on the previous action and
dynamics output. Its goal query leaves the live recurrent state unchanged.

All four models use both objectives. The comparison tests how the dynamics
model uses context. It cannot isolate the effect of either shared component
or establish transfer to other tasks.

![Epoch curves for training loss, prediction, persistence, encoder rank, action shuffling and Direct control](curves.png)

## One-block prediction and direct control

Each prediction covers five environment steps. We evaluate all **396,021**
held-out windows. Raw uses the checkpoint's running BN statistics. Calibrated
uses the same weights with both BN layers refitted on a fixed sample of 8,192
training windows. Each ratio uses the persistence error from the
same BN setting. The persistence, shuffled and Direct columns use calibrated BN.

| Model | Raw MSE | Raw ratio | Cal. MSE | Persistence | Cal. ratio | Shuffled MSE | Direct hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| I-TS | 0.0562 | 0.891 | 0.1461 | 0.0844 | 1.730 | 0.1520 | 8/111 |
| I-RS | 0.0631 | 0.856 | 0.0750 | 0.0907 | 0.827 | 0.0894 | 10/111 |
| I-RSF | 0.0629 | 0.899 | 0.0743 | 0.0878 | 0.846 | 0.0885 | 11/111 |
| I-RS8 | 0.0615 | 0.895 | 0.0718 | 0.0853 | 0.842 | 0.0867 | 10/111 |

Persistence copies the current latent. A ratio (MSE / persistence) below 1 beats that baseline.
Absolute latent errors depend on the scale of each learned representation.
The shuffle test permutes the last action block across windows while retaining
earlier history. It measures action sensitivity. Candidate ranking requires a
separate test.

### Does a longer history help the same RWKV checkpoint?

The sliding evaluation resets recurrence and uses the last three blocks.
The continuous evaluation carries the matrix and both shift states from the
start of each episode and sampling phase. Both receive real observations.
Negative changes favor continuous evaluation.

| Model | Sliding MSE | Continuous MSE | Change vs sliding |
| --- | ---: | ---: | ---: |
| I-RS | 0.07502 | 0.07954 | +6.02% |
| I-RSF | 0.07483 | 0.07428 | -0.73% |
| I-RS8 | 0.07183 | 0.07182 | -0.01% |

### How often does the action head reach the goal?

Direct runs the learned action head without search. Each model starts from
the same 111 held-out cases, three per initial-state family. A case includes
10 expert history steps and a reachable goal 25 steps ahead. The policy
executes five actions at a time for up to 50 steps. A hit requires joint
agent and block position error under 20 pixels in Euclidean norm and wrapped
block angle error under 20°. These cases and this controller differ from the
[earlier v22 CEM benchmark](../../README.md#comparison-with-official-lewm).

| Paired Direct contrast | Difference (percentage points) | 95% interval |
| --- | ---: | ---: |
| I-RS − I-TS | +1.8 | [-2.7, +6.3] |
| I-RSF − I-RS | +0.9 | [-5.4, +7.2] |
| I-RS8 − I-RSF | -0.9 | [-7.2, +5.4] |

All three intervals include zero. These cases do not resolve a difference
in Direct success between the paired models.

Each interval resamples 37 paired families with replacement 5,000 times
(NumPy seed 1894 per contrast). It describes variation across families for
this checkpoint. Training-seed variability remains unknown.

## Representation and physical readout

H is the encoder CLS vector before projection. Z is the projected latent.
Energy is the trace of the centered covariance over 467,024 validation frames.
Effective rank is the exponential of the entropy of the normalized covariance
eigenvalues. A higher rank alone does not establish better control.

| Model | H energy | H rank | Z energy | Z rank | Block error (px) | Angle error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| I-TS | 134.41 | 9.31 | 122.33 | 7.01 | 49.7 | 47.2° |
| I-RS | 135.88 | 9.01 | 120.73 | 7.08 | 43.0 | 43.6° |
| I-RSF | 136.36 | 8.89 | 122.68 | 7.17 | 44.3 | 44.8° |
| I-RS8 | 139.50 | 8.50 | 120.72 | 7.12 | 41.7 | 44.3° |

Physical errors come from a ridge readout fitted on training latents and
applied to the predicted next Z. They measure one-block prediction with that
readout. Multi-block open-loop errors are still pending.

## Training and stability

| Model | Mean loss | Train MSE | Median gradient | P95 gradient | Clipped updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| I-TS | 0.1578 | 0.0718 | 2.06 | 3.89 | 117/117 |
| I-RS | 0.1693 | 0.0749 | 2.72 | 4.54 | 117/117 |
| I-RSF | 0.1653 | 0.0734 | 2.56 | 4.10 | 117/117 |
| I-RS8 | 0.1662 | 0.0719 | 2.60 | 4.18 | 117/117 |

The table summarizes epoch 5, with equal weight per optimizer update and
gradient norms recorded before clipping at 1. The full BPTT run recorded a
nonzero state gradient across segment boundaries in 584/585 updates.
The truncated run recorded zero throughout. Both carry forward state through
the entire episode.

After the handoff at update 488, the next 97 batches averaged 15.89 seconds
per batch for all four models together (196.2 unique transitions per second).
Peak PyTorch memory allocated during those updates was 3.54 GiB. These
timings exclude validation and checkpoint writes.

## Experimental setup

| Model | Dynamics | Training context | Primary evaluation |
| --- | --- | --- | --- |
| I-TS | Causal Transformer | Up to 3 blocks | Sliding |
| I-RS | RWKV-v7 | Up to 3 blocks | Sliding |
| I-RSF | RWKV-v7 | Whole episode, full BPTT | Continuous |
| I-RS8 | RWKV-v7 | Whole episode, gradient cut every 8 blocks | Continuous |

- **Data.** [PushT expert HDF5](https://huggingface.co/datasets/quentinll/lewm-pusht/tree/655cd446b9929369d7d406001da85c15d1457850)
  with a lossless frame cache. Grouping by initial agent position, block
  position and angle before splitting (seed 42) yields 148 training families
  (14,948 episodes) and 37 held-out families (3,737 episodes).
- **Sampling.** Training starts at frame zero of each episode with stride five.
  Each epoch contains 364,610 valid transitions in 116 batches of 128 episodes
  and one batch of 100. Validation includes all five sampling phases.
  Every eligible transition contributes a prediction loss.
- **Models.** ViT-Tiny/14 at 224 × 224, 192-dimensional H and Z, six dynamics
  layers, and a shared architecture for the action head. The Transformer model
  has 18.90M parameters and each RWKV model has 18.97M. Only I-TS and I-RS
  match the training context for a backbone comparison.
- **Objective.** This local adaptation uses the [SADL and INTACT implementation](https://github.com/zju3dv/SADL/tree/193a50621ddfc47a5a5f07c5a93c700b2b22fefc).
  The loss adds next-Z MSE, 0.015 × SIGReg, 0.01 × the unweighted SADL
  penalty, 0.10 × local Gaussian action NLL and 0.05 × goal action NLL.
  The prediction target receives gradients. The goal up to five blocks
  ahead is detached for the action loss. The SADL coefficient is applied once.
  These are experiment-specific weights.
- **Pairing.** Matching modules start from identical weights. Models share
  episode order and use independent, synchronized SIGReg generators (seed
  49317). The encoder outputs are combined before computing statistics.
  BN and SADL use all valid packed samples. SIGReg uses surviving
  samples at each time point, weighted by sample count. State resets at
  episode boundaries.
- **Optimization.** One RTX 3090 Ti with BF16 autocast for the encoder and
  dynamics, FP32 master weights and recurrent matrices. AdamW uses a fixed
  learning rate of 5e-5, betas (0.9, 0.95) and matrix weight decay of 0.001.
  The fused CUDA scan passes the recurrent state and its gradient across
  segments for full BPTT. I-RS8 cuts the state and policy history gradients
  at eight-block boundaries while preserving their forward values.
  At step 488 we continued these four arms from a larger run. All retained
  model, optimizer, BN and RNG tensors matched exactly at the handoff.

## What a hybrid should test

A candidate hybrid would keep RWKV state across the episode and use causal
attention over a small buffer of recent observation and action tokens.
The hypothesis is that recent contact geometry benefits from direct access,
while recurrent state tracks motion over longer intervals.

A fair test would include a full-episode causal Transformer, full BPTT RWKV
and the hybrid, with matched data, model size and planning budgets. Compare
errors at 1, 3, 5 and 10 blocks, candidate-action rank correlation, CEM
success, latency and peak memory. The hybrid has not been trained. CEM,
action ranking and cross-task transfer are unverified for this snapshot.

## Data behind the figure

- [Training](training.csv) contains per-epoch averages, gradient diagnostics
  and counts of updates with nonzero cross-segment state gradients.
- [Validation](validation.csv) includes both BN settings and both evaluation
  modes where applicable. Select `primary=1` and `bn=cal` for the figure.
  The additional SVD rank uses singular values in place of covariance
  eigenvalues. The top-1 and top-10 fields give shares of covariance energy.
- [Direct](direct.csv) contains counts for the same 37 anonymized family IDs
  across all models and epochs.

Run `python docs/pusht-sadl-intact/plot.py` with Matplotlib installed to
rebuild the figure from these tables. This snapshot publishes aggregate
results from an experimental trainer. The repository's v22 training scripts
use a different architecture and objective.
