# PushT · continuous state and planning

[Latest experiment progress](progress.md) · [Chinese report with intervals](report-zh.md) · [Training and evaluation code](../../experiments/README.md)

Full attention retained the most linearly readable history. RWKV achieved the highest Direct success count, but ranked candidate actions less accurately than full attention. Hybrid matched full attention's CEM success count and had the largest ten-step position error on the frozen probe set. The choice of controller changes the comparison.

## Eight layers, 10 epochs, 1,170 paired updates

Each model used the same episodes, seed 3072, ViT-Tiny at 224 px, 128 episodes per batch with the tail retained, SIGReg 0.015, SADL 0.01 applied once, and INTACT local and goal losses. Training used full backpropagation through variable-length episodes. ViT recomputation used chunks of 64 images, with statistics computed over the compact valid population. These weights describe this experiment. All three models use both auxiliary objectives, so these results cannot isolate either objective's contribution.

| Continuous state | Raw BN MSE | Calibrated MSE | Persistence | Shuffled action | Direct | CEM | Action rank ρ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Attention | 0.05793 | 0.05504 | 0.08118 | 0.07745 | 13/111 | 8/111 | 0.311 |
| RWKV-v7 | 0.05859 | 0.05715 | 0.08441 | 0.08180 | 20/111 | 2/111 | 0.236 |
| Hybrid 3∶1 | 0.05457 | 0.05570 | 0.08185 | 0.07903 | 14/111 | 8/111 | 0.256 |

One block contains five simulator actions. Errors cover 396,021 validation windows. Calibration used 8,192 train-only windows. Persistence and shuffled actions share the calibrated model's latent space. The three models can learn different latent scales. Compare physical errors and success rates alongside MSE.

The 111 start–goal pairs come from 37 held-out initial-state families. Each CEM replan used 300 samples, 30 iterations and 30 elites over five blocks, up to ten replans. A separate diagnostic ranks 32 common candidates against simulator costs. These are local paired tasks. Success rates are not directly comparable with the earlier v22 benchmark.

* Hybrid minus RWKV CEM success was +5.41 percentage points, with a paired 95% interval of [+0.90, +9.91]. Hybrid minus Full was 0.00 [−4.50, +5.41].
* RWKV Direct improved by 12.61 points [4.50, 21.62] versus its own reset condition. The difference versus Full was +6.31 [−2.70, +15.32].
* RWKV minus Full action rank correlation was −0.076 [−0.121, −0.032]. Hybrid minus Full was −0.055 [−0.097, −0.014].

[Closed-loop estimates and paired intervals](controllers.json) · [Offline contrasts](offline.json)

![Training, validation, clipping and Direct success](training.png)

## What can a frozen model recover?

We froze the epoch-10 calibrated checkpoints. A common set of 24,139 windows from 29 held-out families has ten past and ten future blocks, selecting longer episodes. Family means have equal weight. All probes fit on the training split. History gain is the change in block-position R² against an equal-width reset probe. Future rollouts use the current latent, past state and recorded future actions. They receive no future observations.

| Model | History gain at lag 10 | Position error at +1 | +3 | +5 | +10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full Attention | 0.441 | 31.79 | 35.60 | 39.26 | 51.74 |
| RWKV-v7 | 0.291 | 32.65 | 36.60 | 41.62 | 50.02 |
| Hybrid 3∶1 | 0.334 | 31.90 | 36.87 | 43.08 | 58.69 |

At +10, RWKV minus Full was −1.72 px [−5.58, +2.14]. Hybrid minus RWKV was +8.67 px [+3.33, +14.05]. The difference from a static physical block at +10 had an interval spanning zero for each model. Clearing Hybrid's recurrent state reduced lag-10 gain to 0.142. Clearing its local KV only reduced it to 0.321. These interventions measure probe accessibility and can produce unfamiliar states.

![Frozen history, future prediction and transfer probes](frozen.png)

![State, observation and action controls](controls.png)

For PushT → TwoRoom, image-based position readout from frozen encoder features achieved R² of 0.65–0.68. Recursive predictions decoded far outside the valid coordinate range in all three models, even at the first step. The probe used TwoRoom training data to standardize actions and fit readouts. Action semantics, visual domain shift and readout extrapolation remain confounded. This provides no evidence of zero-shot control.

[All probe estimates and contrasts](paired.csv) use 5,000 paired bootstrap draws over families for PushT or episodes for TwoRoom. Intervals are pointwise, without multiplicity correction or training-seed uncertainty.

## Earlier six-layer comparison

This separate four-model run also reached 10 epochs. The earlier [epoch-6 snapshot](../pusht-sadl-intact/README.md) remains available for comparison. The first two rows use a three-block sliding window. The last two carry state through the episode.

| Model | Calibrated MSE | Direct | CEM |
| --- | ---: | ---: | ---: |
| I-TS · Transformer | 0.13481 | 17/111 | 1/111 |
| I-RS · RWKV | 0.05337 | 15/111 | 7/111 |
| I-RSF · full BPTT | 0.05496 | 17/111 | 4/111 |
| I-RS8 · truncated BPTT | 0.05339 | 18/111 | 2/111 |

[Six-layer curves](six-layer.png) · [Six-layer controller results](six-layer-controllers.json)

## Follow-up experiments

The [progress page](progress.md) tracks the Hybrid gradient intervention and the length study separately. The latter compares resets every 8 or 16 steps with the whole-episode reference, on 111 continuous 256-step simulator trajectories. The [simulator coverage plot](paths.png) describes the input data. A feedback policy generated the recorded actions, which can indirectly convey state information.
