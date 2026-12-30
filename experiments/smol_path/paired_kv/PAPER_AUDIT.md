# PushT reference audit and closed-loop controls

The [paired SFT runs](PROGRESS.md) used 640,000 sampled frames each. The published PushT study used the same sample count over **16 times as many optimizer updates**. Both of our policies still have substantial action error on their own demonstrations. The next useful control is the original frozen SmolVLA recipe at the published update count.

## What the study measured

The 68% target comes from the [independent PushT study, Table 3](https://arxiv.org/html/2612.05650v1#S4.SS3). Its best SmolVLA variant trains the visual encoder as well as the action expert. The comparable frozen-vision reference is the 20,000-update run from [Tables 1 and 2](https://arxiv.org/html/2612.05650v1#S4.SS2).

| Training recipe | Successful episodes per 100 by training seed | Mean ± sample SD |
| --- | --- | --- |
| Frozen vision, 20k updates | 43, 39, 45 | 42.33 ± 3.06% |
| Vision and expert, 20k updates | 70, 73, 65, 62 | 67.50 ± 4.93% |

[Recounting the authors' episode flags](https://github.com/nellopai/pusht-vla/tree/65f9c159419132a76678bc2dd4c3cf6fbfefd505/results/runs) reproduces the rounded values. The [repository](https://github.com/nellopai/pusht-vla/tree/65f9c159419132a76678bc2dd4c3cf6fbfefd505) omits training checkpoints and the [training script](https://github.com/nellopai/pusht-vla/blob/65f9c159419132a76678bc2dd4c3cf6fbfefd505/scripts/train_smolvla.sh) disables Hub upload. No corresponding paper checkpoint was located. The simulation below uses independently available weights.

The authors' seed 1000 frozen model reached 5, 29, 47 and 43 successes at 5k, 10k, 15k and 20k updates with eight executed actions. At 20k, executing all 50 actions gave 10 successes. The 15k score is a retrospective observation.

| Setting | Published frozen run | Our paired run | Independent frozen checkpoint |
| --- | ---: | ---: | ---: |
| Global training batch | 32 | 512 | 64 |
| Optimizer updates | 20,000 | 1,250 | 20,000 configured |
| Sample positions | 640,000 | 640,000 | 1,280,000 configured |
| Warmup | 1,000 | 41 | 1,000 configured |
| Cosine schedule length | 20,000 | 1,250 | 30,000 configured |

The published and local paired runs share the nominal peak learning rate of 0.0001 and floor of 0.0000025. Our shorter run scales the default warmup in proportion to 1,250 / 30,000. The independent trainer's actual optimizer history was unavailable. Batch, update count, schedule, runtime and training order remain confounded.

## Local closed-loop results with ten environments

![Same-start evaluation and action fitting](pusht_controls.png)

We followed the [evaluation script](https://github.com/nellopai/pusht-vla/blob/65f9c159419132a76678bc2dd4c3cf6fbfefd505/scripts/run_evals.sh) for start seeds 1000–1099, ten parallel environments, a 300-step horizon, the training instruction, ten Euler steps, 50 predicted actions and eight executed actions. We used the same offline policy runtime and simulator across controls. Each model received the same seeded Gaussian stream with fixed row order. We checked the initial observations, first noise batch and number of calls for every block. Peak coverage is the highest raw overlap in an episode, averaged over all 100 episodes. Success requires overlap strictly above 95%. The environment scales and clips the reward separately.

| Policy | Success | Mean peak coverage | Reached 90% |
| --- | ---: | ---: | ---: |
| Released SmolVLA base with PushT I/O | 0/100 | 7.22% | 0 |
| Our frozen SmolVLA | 1/100 | 41.64% | 5 |
| Our frozen Hybrid | 2/100 | 45.99% | 6 |
| Independent PushT SmolVLA | 35/100 | 81.51% | 71 |

* The [official base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) is a negative control. We supplied one camera, two coordinates with PushT normalization and the first two action channels. Its original SO-100 interface has three cameras and six motor dimensions. Its score has no direct paper counterpart.
* The [independent checkpoint](https://huggingface.co/jubba/smolvla_pusht_20k_10_14_2025/tree/552e7aa36871c93b4201cc3afe27cedb2c453094) identifies the same base in its [training configuration](https://huggingface.co/jubba/smolvla_pusht_20k_10_14_2025/blob/552e7aa36871c93b4201cc3afe27cedb2c453094/train_config.json). Both model files passed the Hub SHA-256 checks. All 345 tensors outside the 155 expert and projection tensors match exactly. The independent model's success interval is 26.4–44.7% using a 95% Wilson interval over starts. Independent and local SmolVLA scores differed by 34 percentage points. Mean peak coverage differed by 39.87 points with a paired bootstrap interval of 32.92 to 46.70 points.
* Our Hybrid and SmolVLA differed by one success (exact paired p = 1.0). Their coverage difference was +4.36 points with a paired 95% interval from −2.02 to +10.57.
* The same simulator can produce substantially better control with a different fitted policy. Sampling noise, software, decoding and floating-point details can still differ from the paper. Replaying these checkpoints does not establish the paper's vision-tuned score independently.

## Paired follow-up with the original 25-environment blocks

The following tests preserve the earlier paired run's time-indexed noise stream and accelerator type. They form a separate comparison from the ten-environment tests. All 200 original ten-action episodes replayed with identical success, length and out-of-bounds counts. The maximum peak-coverage difference was below 4e-16. All paired starts and initial plans matched within each model.

| Execution interval | SmolVLA | Hybrid with history | Hybrid with history cleared |
| --- | ---: | ---: | ---: |
| 8 | 0/100 · 41.25% | 3/100 · 45.67% | 0/100 · 48.12% |
| 10 | 0/100 · 37.31% | 4/100 · 47.22% | 1/100 · 46.48% |

Each cell shows successes and mean peak coverage. Hybrid reads the current observation and previous state from five-action transitions. Eight does not divide evenly into that clock. [The evaluator](execute_eight.py) maintains the five observation phases used in training. A decision at time t uses the stream ending at t, with observations t−5, t−10 and so on, and only actions already sent to the simulator. The reset intervention keeps the current visual input and reads an empty past at every decision. This differs from deleting the entire world-model residual.

* At eight actions Hybrid exceeded SmolVLA by three successes, exact paired p = 0.25. The peak difference was +4.41 points, paired 95% interval −1.75 to +10.74.
* Retaining history added three successes at both intervals, exact paired p = 0.25 and 0.375. Peak differences were −2.46 points (−8.99 to +4.03) and +0.74 points (−4.84 to +6.32). These exploratory single-training-seed tests cannot establish a reliable memory benefit.
* A separate cross-device check using the paired noise schedule also gave 0/100 and 3/100 at eight actions, with 43.61% and 46.04% peak coverage. The first plans differed across devices, so we keep those repetitions separate.

## Where the gap appears

For each of the 206 [training demonstrations](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19) we selected the midpoint once and sampled four plans with matched noise. The metric is mean Euclidean XY error per action over the first eight actions, in the 512-unit control workspace. These are in-sample diagnostics. Resampling whole demonstrations 10,000 times gives the following intervals.

| Model | Mean distance to demonstrated action | 95% interval |
| --- | ---: | ---: |
| Official base with PushT I/O | 62.50 | 58.55–66.52 |
| Our frozen SmolVLA | 30.96 | 28.41–33.76 |
| Our frozen Hybrid | 30.42 | 27.89–33.21 |
| Independent frozen checkpoint | 14.88 | 13.80–15.98 |

* Hybrid's paired difference from local SmolVLA was −0.54 units (−1.54 to +0.47). Clearing history moved its commands by 6.31 units on average, but increased error by only 0.48 (−0.09 to +1.03). Removing the entire world residual increased error by 59.16. The latter is an out-of-distribution intervention and also removes current-image information.
* The [Hybrid interface](layer_kv.py) supplies 16 layers of K/V with the original shapes. Its temporal features come from eight 192-wide blocks, expanded through frozen transposed encoder weights into 16 regions. The original 64 raw visual tokens remain available. This preserves the interface while changing the context each expert layer receives. The same-prefix check yielded identical actions. The usefulness of the learned representations remains an open question.
* The relative L2 shift from the released BF16 expert weights was 4.19% for our SmolVLA, 4.21% for Hybrid and 18.91% for the independent checkpoint. All three retained the same 33 normalization tensors as the base. These observations suggest testing the optimizer budget before changing precision or architecture. They do not identify which training difference caused the gap.
* PushT normalizer differences were below 0.000008 per coordinate. The prompt had the same 14 active token IDs and attention mask as the tokenizer. Replacing the masked padding ID 0 with the tokenizer's ID 2 yielded identical full plans for 32 demonstration frames in both SmolVLA checkpoints.

## Recheck the records

```sh
python experiments/smol_path/paired_kv/audit_pusht.py /path/to/pusht-vla/results/runs
python experiments/smol_path/paired_kv/test_execute_eight.py
```

The first command needs only the Python standard library. Add `--local /path/to/paired-run /path/to/audit-run` and NumPy to verify paired receipts. The second command tests block timing, state phases, prefix consumption and resets with a deterministic CPU fixture. The live evaluator uses the [existing runtime](README.md). Only aggregate measurements and verification code are published.
