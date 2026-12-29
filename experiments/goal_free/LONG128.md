# SO-100 continuation with 128-step windows

The 3:1 Hybrid continues from the verified 64-step [SADL 0.10 parent](SADL.md) after 2,600 updates. This choice follows the last run in the queue. The separate [PushT comparison](PUSHT_SFT.md) still uses the original 64-step parents. No control result determined the choice of pretraining batch.

## Four-GPU throughput

Each trial ran on four RTX 4090 GPUs with an enforced power limit of 250 W per card. Both trials used the same 4,096 ordered windows for measurement, following 512 warmup windows. They started with identical restored model and optimizer tensors and SIGReg state. The two batches group the windows differently and therefore take different numbers of optimizer steps.

| Global batch | Local batch | Updates timed | Mean step | p95 step | Transitions/s | Peak GPU memory | Mean GPU utilization |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 32 | 32 | 933 ms | 950 ms | 17,558 | 14.62 GiB | 86.2% |
| 256 | 64 | 16 | 1,009 ms | 1,047 ms | 32,481 | 21.30 GiB | 89.5% |

The steady-state wall time covers the input pipeline, forward and reverse passes, global statistics, gradient reduction and AdamW updates. Graph capture, initialization, separate validation, and checkpoint writes are excluded. Each window contributes 128 transitions. Peak device usage and GPU utilization come from sampled NVIDIA telemetry in the timed region, with 49 and 26 samples per card respectively. PyTorch's peak active allocation was 4.01 and 7.59 GiB per card in these regions. CUDA graphs, cached allocations and runtime memory contribute to the larger device measurements.

Batch 256 delivered 85.0% higher throughput. It was faster in both halves of the measurement. The original batch 256 trial left as little as 166 MiB free. Using expandable allocator segments and recomputing the spatial adapter during the backward pass increased the minimum sampled headroom to 2,272 MiB. The optimized trial also completed all 963 validation windows. The run selected 256 for throughput. This experiment does not establish an optimal batch for predictive accuracy.

## Method and checks

- Frozen SmolVLA visual features use 16 tokens of width 768 per observation. The [prefetch utility](grid_prefetch.py) reads one batch ahead in a CPU thread, stages pinned tensors, and copies them on a separate CUDA stream. The training stream waits on a completion event and records its use of each device tensor. Graph capture precedes overlapped loading.
- A synchronous first update was repeated from the parent with asynchronous loading. Input bytes, updated parameters, optimizer tensors, per-rank random streams and training metrics matched exactly within each batch configuration. The optimized and original trials also matched end-of-trial model, AdamW and SIGReg digests for each batch size. All trial updates were discarded.
- The [128-step head](long_horizon.py) preserves the original 64 learned positions and uses independent copies for positions 65–128. AdamW retains the old moments and step counter. Moments for the added positions start at zero. The future mask remains causal. The first direct query covers all 128 controls and the midpoint query covers the last 64 with real history. Their combined mean receives weight 0.25.
- The teacher carries RWKV state and local keys and values across the midpoint. The autoregressive branch propagates a single latent for 128 steps with losses at 4, 8, 16, 32, 64 and 128, each weighted by 0.05. The initial state resets at window boundaries. Gradients of the final teacher readout reached the first latent. For a separate two-window-per-rank probe, the smallest gradient norms across ranks from only the terminal recursive loss to the initial and halfway latents were 0.004945 and 0.000125. Future targets retain gradients.
- BN, SIGReg and SADL operate on the global batch. The learning rate stays at 0.00005, gradient clipping at 1, SIGReg at 0.015 and SADL at 0.10 applied once. The model has no INTACT or goal input. Changing the batch changes the regularization statistics. During the timed windows the SADL penalty was positive on 28/32 updates at 128 and 0/16 at 256. The mean unweighted SIGReg term was 3.65 and 6.83 respectively. This short comparison motivates tracking the activation fraction alongside validation metrics throughout training.

## Training scope

This stage uses the existing contributor split of the curated LeRobot v2 SO-100 subset. Its split manifest SHA-256 is `53b84ae36f2e650b29f8028192faea73f353ee305a69e24fde1be6d80b836868`. Each transition spans three 30 Hz commands. The frozen tower uses `lerobot/smolvla_base` revision `5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`, 256 px inputs and BF16 feature grids. The full SmolVLA pretraining corpus may differ. The Hybrid uses seed 1000.

Of the original 16,252 training and 987 validation episodes, 9,086 and 685 respectively contain at least 128 transitions. Shorter episodes are excluded. Windows stay within one trajectory. The training set has 11,678 non-overlapping candidate windows per epoch with seeded offsets and shuffling. Each epoch uses 45 full batches, or 11,520 windows and 1,474,560 transitions, and drops the shuffled tail of 158. Ten additional epochs give 450 updates.

Validation uses 963 fixed 128-step windows and the original BN running statistics before training and at each epoch boundary. Direct and recursive predictions use a fixed initial latent as their static reference. Teacher predictions use the last observed latent. The midpoint branch preserves the observed history when shuffling future controls. The 64-step validation population contains additional episodes, so the 128-step baseline is measured afresh.

Each epoch ends with one atomic checkpoint containing the model, optimizer, window identities and all four random streams. The epoch snapshot links to the same file. At startup, a check caught an unintended RNG reset in the empty-directory path before any new checkpoint was committed. The corrected startup inherits the parent streams, verifies them before and after validation, and exactly reproduces the benchmark's first update.

## Keeping all four devices busy

At update 135 the job restarted from the verified epoch 3 snapshot. The new validation path fills the first two local history slots eagerly, then replays one CUDA graph per batch shape. Repeating the entire epoch 3 evaluation took 5.44 seconds. All reported fields except elapsed time matched the original evaluation exactly, including the spectra, action interventions, errors and window digest. Training checks the CPU, CUDA and SIGReg streams across the restart and replay.

| Warm epoch | Training | Blocking save or copy | Validation | Total on critical path | GPU utilization |
|---|---:|---:|---:|---:|---:|
| 3, synchronous | 45.48 s | 10.77 s | 29.36 s | 85.61 s | 55.3% |
| 5, overlapped | 45.94 s | 0.31 s | 4.53 s | 50.79 s | 90.3% |

These two epochs measure the same workload on different training samples. The sum excludes initialization, graph capture, and the final drain at job completion. The epoch 5 write and verification took 8.40 seconds in the background, overlapping validation and the next epoch. One CPU snapshot may be in flight. A saved cursor advances only after verification. Utilization averages 38 and 23 samples per card, respectively, aligned to second-resolution logs. The denser batch benchmark above covers training alone.

## Long-window validation

Validation uses the fixed 963-window split. Epoch 0 is the restored parent with the extended head. Ratios divide the mean error by its branch-specific static baseline. A positive shuffle percentage means that using the correct actions lowered MSE.

| Epoch | H cov. rank | Z cov. rank | One-step MSE | Persistence | Direct ratio | Recursive ratio | History ratio | Direct shuffle | Recursive shuffle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 18.27 | 8.42 | 0.024130 | 0.014887 | 1.0247 | 1.4272 | 0.9751 | -0.0735% | +0.0590% |
| 1 | 18.57 | 8.51 | 0.024730 | 0.015127 | 1.0260 | 1.4646 | 0.9868 | -0.0638% | +0.0299% |
| 2 | 18.31 | 8.49 | 0.024349 | 0.014846 | 1.0361 | 1.5005 | 0.9999 | -0.0726% | +0.0346% |
| 3 | 18.76 | 8.35 | 0.024753 | 0.015070 | 1.0435 | 1.4138 | 1.0027 | -0.0729% | +0.0894% |
| 4 | 19.14 | 8.42 | 0.026119 | 0.015471 | 1.0488 | 1.5195 | 1.0030 | -0.0690% | +0.1004% |
| 5 | 18.92 | 8.56 | 0.026002 | 0.015308 | 1.0496 | 1.4953 | 1.0141 | -0.0635% | +0.0057% |
| 6 | 19.19 | 8.78 | 0.025748 | 0.015061 | 1.0407 | 1.4893 | 0.9971 | -0.0286% | +0.0806% |
| 7 | 19.49 | 8.75 | 0.027567 | 0.016167 | 1.0629 | 1.5310 | 1.0147 | -0.0444% | +0.0700% |
| 8 | 19.89 | 8.85 | 0.026878 | 0.015480 | 1.0689 | 1.4785 | 1.0279 | -0.0227% | +0.0953% |
| 9 | 20.23 | 9.10 | 0.027700 | 0.015501 | 1.0717 | 1.5200 | 1.0240 | -0.0249% | +0.0410% |
| 10 | 19.85 | 9.28 | 0.027156 | 0.015205 | 1.0704 | 1.5495 | 1.0302 | -0.0049% | -0.0018% |

| Epoch | Mean training loss | Training one-step MSE | Mean SIGReg before weighting | SADL active | Gradients clipped |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.117981 | 0.007941 | 6.7380 | 0/45 | 0/45 |
| 2 | 0.115275 | 0.007813 | 6.5794 | 14/45 | 0/45 |
| 3 | 0.115224 | 0.007806 | 6.5781 | 30/45 | 0/45 |
| 4 | 0.113686 | 0.007851 | 6.4651 | 33/45 | 0/45 |
| 5 | 0.112503 | 0.007712 | 6.4227 | 36/45 | 0/45 |
| 6 | 0.111830 | 0.007741 | 6.3735 | 40/45 | 0/45 |
| 7 | 0.110942 | 0.007833 | 6.2935 | 39/45 | 0/45 |
| 8 | 0.109688 | 0.007793 | 6.2229 | 42/45 | 0/45 |
| 9 | 0.108514 | 0.007744 | 6.1507 | 42/45 | 0/45 |
| 10 | 0.106654 | 0.007757 | 6.0326 | 43/45 | 0/45 |

In the first epoch, the minimum measured capacity minus demand was +0.000898. The one-sided SADL penalty remained zero on all 45 updates. The weight was 0.10 throughout. After the first atomic save, a counter check flagged three empty AdamW entries introduced by a diagnostic lookup. All 295 active entries matched the parent parameter IDs, with step 2,645 and finite moments. A read-only diagnostic now checks active parameter IDs and empty slots separately. All four workers resumed at update 45 and evaluated that checkpoint before proceeding.

## Verified completion

All 450 updates, ten atomic checkpoints, eleven complete validation passes and the final export passed verification. The last AdamW update was 3,050. The maximum gradient norm was 0.3521. No step triggered clipping or a non-finite check. The SADL penalty was positive on 319 of 450 updates, including 43 of the final 45 updates.

Epochs 5–9 averaged 50.46 seconds on the critical path, with 45.65 seconds of training, 0.31 seconds of checkpoint staging and 4.50 seconds of validation. GPU utilization averaged 87.8% over 115 samples per card in those epochs. This excludes the restart in epoch 4 and the final export and drain in epoch 10. The highest device memory sample across formal runs was 21.89 GiB. The smallest sampled free capacity was 1668 MiB. GPU temperatures reached 57 °C.

The following measurements use only the fixed holdout. Centered energy is the sum of covariance eigenvalues. The two rank columns exponentiate entropy after normalizing either the eigenvalues or their square roots.

| Epoch | Site | Energy | Covariance rank | Singular-value rank | Top eigenvalue share |
|---:|---|---:|---:|---:|---:|
| 0 | H | 140.299 | 18.27 | 121.33 | 27.08% |
| 0 | Z | 40.675 | 8.42 | 54.43 | 32.99% |
| 10 | H | 142.420 | 19.85 | 121.43 | 24.69% |
| 10 | Z | 39.496 | 9.28 | 58.65 | 30.09% |

| Final validation | Mean MSE | Mean baseline | Ratio | Terminal ratio | Shuffle change |
|---|---:|---:|---:|---:|---:|
| Teacher, observed history | 0.027156 | 0.015205 | 1.7860 | 1.7899 | +0.0128% |
| Direct, fixed anchor | 0.078453 | 0.073292 | 1.0704 | 1.0186 | -0.0049% |
| Recursive, fixed anchor | 0.113562 | 0.073292 | 1.5495 | 1.5266 | -0.0018% |
| Direct, 64 observed steps | 0.071584 | 0.069483 | 1.0302 | 1.0027 | -0.0378% |

The terminal ratio uses the final prediction at position 128. For the midpoint head this is 64 steps after the second anchor. Shuffling cyclically pairs the observations with a different action sequence within each fixed validation shard.

Covariance rank rose for both H and Z. Mean one-step, direct and recursive errors still exceeded their respective static baselines. Latent scale and the training regularizers change during optimization. The throughput comparison did not train a matched 128-batch control for ten epochs, so these results cannot isolate the effect of batch size or sequence length. The separate PushT policies use the 64-step parents. No control evaluation used this continuation.

## Reusable components

The [epoch helpers](epoch_runtime.py) expose a validation replay and a rank-zero snapshot writer. Supply the model's one-step prediction and state-flattening functions to `Replay`. Capture in evaluation mode with fixed shapes on the current GPU, away from asynchronous prefetch. Reset both latent and state before each intervention. Clone replay outputs that need to survive the next step. Pass `EpochWriter` a destination and a verifier that raises on failure. The caller gathers each rank's random streams, includes the model, optimizer, step and plan, and retains verified epoch links. Close the writer before final export.

The public prefetch helper accepts a feature path callback and a feature specification in place of the private cache layout. Each trusted archive contains grid, actions, identity, source and spec. Pass rank-local window lists to `Pipeline.batches`. Check the finite flag returned with each batch. Use `overlap=False` for the initial graph capture. Run the tests from the checkout root.

```sh
PYTHONPATH=src python experiments/goal_free/test_long_horizon.py
```
