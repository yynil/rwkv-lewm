# Paired PushT transfer and policy evaluation

This experiment asks how the [SO-100 pretraining weight](SADL.md) affects downstream control after the same amount of task adaptation and supervised policy training. The comparison fixes the downstream recipe before seeing any policy scores. Results will be assessed after all three evaluations finish.

## What varies

The only intended training intervention is the upstream SADL coefficient, either 0.01, 0.03 or 0.10. Each downstream run starts with its own verified epoch 10 SO-100 core. A run can enter the transfer queue as soon as its parent has passed verification. Each policy starts independently from the same initialization.

## What stays fixed

| Stage | Shared configuration |
|---|---|
| Input | Frozen 256 px SmolVLA vision tower with 4 × 4 pooled tokens |
| PushT world model | 1,536 training trajectories, batch 128, seed 1000, fresh action encoder and optimizer |
| Adaptation | Full BPTT, 3 epochs at 64 steps, 3 at 128 and 4 at 256, totaling 264 updates |
| Objective | One-step, multi-scale recursive and direct action-prefix prediction, SIGReg 0.015 and SADL 0.01 |
| World validation | All 111 held-out 512-step trajectories at initialization and after every epoch, original and training-only recalibrated BN |
| Policy input | Frozen vision features, agent position and recent motion, projected latent and gated dynamics memory |
| Flow SFT | 206 demonstrations, 25,650 frames, batch 32, 20,000 updates, predict 8 actions and execute 5 |
| Closed loop | Final EMA policy, 100 common starts per condition, up to 300 simulator steps each |

World-model adaptation removes the target marker. The policy stage uses the original task observations, which can include the target. The world model and vision tower stay frozen throughout SFT. No PPO, search or test-based checkpoint selection is scheduled.

The run uses the final adapted world model with BN recalibrated on a fixed training subset. It checks the window order and anchors at every adaptation step. The policy checkpoints record the initialization, demonstration order and sampled flow noise for cross-run checks. Atomic checkpoints include the optimizer and random state. Policy checkpoints also include the exponential moving average.

## Closed-loop measures

Each condition uses simulator seeds 1000 through 1099 and identical policy noise settings. Conditions include the original image, reduced brightness, a directional shadow and additive Gaussian noise. Success requires coverage greater than 95%. The primary endpoint is clean success after SFT. Perturbed conditions are reported separately. The inputs share the same starts across conditions, so the four conditions should not be pooled as 400 independent starts.

The [metric helper](pusht_metrics.py) reports successes, mean peak coverage, episode length and a 95% Wilson interval for each condition. For paired changes relative to 0.01, it matches the simulator seed, counts gains and losses, reports the rate difference in percentage points and computes an exploratory two-sided exact McNemar test. The tests are unadjusted for multiple comparisons. Intervals describe start-level variation under one trained policy. The experiment does not measure training-seed uncertainty.

The policy also observes visual features directly. Even a successful policy would require further ablations to isolate the contribution of recurrent memory. Effective ranks and prediction errors are reported as separate world-model diagnostics.

Run the CPU metric checks from the checkout root.

```sh
python3 -B experiments/goal_free/test_pusht_metrics.py
```

## Verified transfer progress

Only epochs with complete raw and recalibrated BN validation are shown. The epoch 0 evaluation precedes any PushT update. Clipping counts refer to training. Error ratios below 1 indicate lower validation MSE than the corresponding persistence or static baseline. Shuffle columns report the percentage change in mean MSE with mismatched actions. Direct prediction uses 64-step segments and recursive prediction runs for 512 steps. These diagnostics do not measure simulator success.

| Pretraining SADL | Epoch | Clipped updates | BN | One-step ratio | Direct ratio | Recursive ratio | One-step shuffle | Direct shuffle | Recursive shuffle |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 0.01 | 0 | — | raw | 2.0572 | 11.1984 | 5.9142 | +0.108% | +0.050% | -0.009% |
| 0.01 | 0 | — | cal | 2.5950 | 2.0860 | 3.2704 | -0.022% | +0.054% | -0.002% |
| 0.01 | 1 | 35/48 | raw | 1.3873 | 0.7635 | 0.5965 | +1.693% | +0.444% | +1.591% |
| 0.01 | 1 | 35/48 | cal | 1.2578 | 0.7811 | 0.7302 | +2.383% | +0.478% | +0.779% |
| 0.01 | 2 | 1/48 | raw | 1.1297 | 0.7393 | 0.5529 | +15.622% | +1.503% | +12.951% |
| 0.01 | 2 | 1/48 | cal | 1.1097 | 0.7387 | 0.5328 | +17.040% | +1.536% | +14.111% |
| 0.01 | 3 | 16/48 | raw | 0.9582 | 0.7135 | 0.5046 | +48.928% | +3.995% | +38.413% |
| 0.01 | 3 | 16/48 | cal | 0.9508 | 0.7116 | 0.5168 | +49.457% | +3.948% | +37.087% |
| 0.01 | 4 | 20/24 | raw | 0.8895 | 0.6802 | 0.3903 | +64.934% | +5.257% | +61.505% |
| 0.01 | 4 | 20/24 | cal | 0.8892 | 0.6810 | 0.4680 | +64.169% | +5.157% | +48.588% |
| 0.01 | 5 | 21/24 | raw | 0.8243 | 0.6633 | 0.3962 | +81.363% | +7.349% | +77.810% |
| 0.01 | 5 | 21/24 | cal | 0.8243 | 0.6628 | 0.4782 | +81.317% | +7.268% | +56.853% |
| 0.01 | 6 | 17/24 | raw | 0.7671 | 0.6493 | 0.4312 | +95.734% | +9.374% | +71.339% |
| 0.01 | 6 | 17/24 | cal | 0.7748 | 0.6479 | 0.5771 | +95.525% | +9.440% | +41.085% |
| 0.01 | 7 | 7/12 | raw | 0.7513 | 0.6396 | 0.3487 | +106.379% | +10.996% | +104.307% |
| 0.01 | 7 | 7/12 | cal | 0.7593 | 0.6408 | 0.5246 | +104.195% | +10.790% | +48.137% |
| 0.01 | 8 | 9/12 | raw | 0.7279 | 0.6355 | 0.3572 | +109.925% | +11.453% | +95.772% |
| 0.01 | 8 | 9/12 | cal | 0.7342 | 0.6357 | 0.4622 | +109.853% | +11.533% | +63.658% |
| 0.01 | 9 | 12/12 | raw | 0.7235 | 0.6287 | 0.3629 | +123.546% | +13.418% | +103.557% |
| 0.01 | 9 | 12/12 | cal | 0.7222 | 0.6289 | 0.5937 | +119.927% | +13.023% | +47.967% |
| 0.01 | 10 | 10/12 | raw | 0.6934 | 0.6236 | 0.3941 | +122.817% | +13.562% | +93.184% |
| 0.01 | 10 | 10/12 | cal | 0.7023 | 0.6230 | 0.4390 | +121.965% | +13.644% | +76.842% |
| 0.03 | 0 | — | raw | 1.8741 | 4.5114 | 9.0185 | +0.369% | +0.121% | +0.041% |
| 0.03 | 0 | — | cal | 2.6725 | 2.0600 | 2.9498 | -0.023% | +0.086% | -0.060% |

## Policy evaluation status

Only verified final policies with all four complete evaluations are included. Success counts use 100 starts per condition.

| Pretraining SADL | SFT updates completed | Clean | Dark | Shadow | Noise |
|---|---:|---:|---:|---:|---:|
| 0.01 | 20,000 | 3 | 1 | 0 | 0 |
| 0.03 | Pending | — | — | — | — |
| 0.10 | Pending | — | — | — | — |

### Completed evaluations

Wilson intervals are 95% intervals for each condition. Mean peak coverage uses every evaluation start, including failures. A successful episode exceeds 95% coverage within 300 steps.

| Pretraining SADL | Condition | Success rate | Wilson interval | Mean peak coverage |
|---|---|---:|---:|---:|
| 0.01 | clean | 3% | 1.0% to 8.5% | 34.8% |
| 0.01 | dark | 1% | 0.2% to 5.4% | 29.5% |
| 0.01 | shadow | 0% | 0.0% to 3.7% | 15.7% |
| 0.01 | noise | 0% | 0.0% to 3.7% | 20.4% |

Matched policy comparisons will follow verification of all three runs.
