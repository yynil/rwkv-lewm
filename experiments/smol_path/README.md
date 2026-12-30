# A fresh Hybrid world model with the SmolVLA front end and action expert

The [new paired SFT experiment](paired_kv/README.md) compares the original SmolVLA backbone with a layerwise Hybrid readout on the same PushT examples. Its [verified curves and results](paired_kv/PROGRESS.md) are separate from the earlier three-token experiment below.

This run starts at the frozen visual tower and native pixel-shuffle connector of [SmolVLA base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6). The spatial encoder, temporal dynamics, action encoder and prediction heads start from random weights. Earlier PushT checkpoints and interface trials are excluded. The initialization record has `parent = null` and seed 1000. All four ranks agreed on the initial model digest `4dfb03717cff293613134de302892c9aa6d6fcfeb36d7cfe4ae9a6a49c0ec0a4`.

## Training order

1. Pretrain the 17,829,910 parameter Hybrid on the [SO-100 split](../goal_free/LONG128.md). The train and validation partitions contain 16,252 and 987 trajectories. Each 512 square image yields 64 connector tokens of width 960. Inside the world model, fixed 2 by 2 spatial averaging produces 16 tokens, then a learned spatial layer produces H. The eight temporal layers use the pattern RRRLRRRL with RWKV-v7 and local attention. There are no instructions, task goals, INTACT or policy gradients in this stage.
2. Transfer the new world model to marker-free PushT sequences, replacing the action input to match the new controls. Validate the original BN statistics and statistics recalibrated on training data. Check the parent digests before training the policy.
3. Freeze the adapted world model. Fit the released action expert and projections by flow matching on [206 PushT demonstrations](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19). The scheduled budget is 25 epochs with 50 updates of 512 examples per epoch. Save the SFT weights and evaluate them in closed loop.
4. Start PPO from the saved SFT weights and evaluate again on the same 100 simulator seeds. PPO and these training budgets are experiment choices. The closed-loop criterion is coverage above 95 percent within 300 steps.

The SO-100 run uses full backpropagation within 128-step and 64-step windows at 10 Hz. The global batch is 384, split equally over four workers. A training epoch contains 11,678 long windows and 10,014 short windows. Deterministic repeats complete each final training batch, giving 58 updates per epoch and 580 over ten epochs. The validation counts are 963 and 646 with no repeats. Each epoch ends with validation and an atomic checkpoint. SIGReg has weight 0.015, SADL 0.01 applied once, direct prefix prediction 0.25 and recursive prediction 0.05. The future latent targets retain gradients.

## What changes at the expert boundary

The action expert uses the original 16 layers of width 720, 50-action chunks and ten flow integration steps. All 155 expert and projection tensors are initialized from the pinned base model. The full language decoder is absent. Frozen language embeddings, state and image tokens, and three additional readouts from the new world model supply the prefix. H, Z and the last causal transition are padded to width 960. The frozen layer-specific normalization and key/value projections feed the expert. The expert can use image tokens directly. Paired controls clear history or mask all three world readouts to measure dependence on the world model. This interface differs from the original SmolVLA decoder.

## Portable checks

This directory provides the window sampler, spatial input layer, expert interface and offline tests. Machine-specific training services, datasets and checkpoints are kept outside the repository. Use PyTorch, NumPy, Transformers, safetensors, tokenizers and [LeRobot with SmolVLA support](https://github.com/huggingface/lerobot/tree/9f4476652dc4371618fcbe1607620e2e3b9e46a2). The asset directory should contain `config.json` and `model.safetensors` from the SmolVLA revision above, with `vlm/config.json` and `vlm/tokenizer.json` from [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad).

```sh
python experiments/smol_path/test_expert.py /path/to/assets
```

The CPU checks use synthetic observations and the actual expert weights. They cover window boundaries, expert gradients, history and masking interventions, and replay of the executed action likelihood with shared noise. The initial distributed training checks also passed on both window lengths. The [PushT closed-loop evaluation](#pusht-closed-loop-evaluation) reports downstream results.

## SmolVLA action expert audit

The published SFT and PPO runs used the original [experimental interface](expert.py). The checks below use the base weights **before** PushT SFT. They start from cached connector tokens, so they exclude image preprocessing and the vision tower. The reference loads the original 16 text layers and uses the pinned [LeRobot model](https://github.com/huggingface/lerobot/blob/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/policies/smolvla/modeling_smolvla.py) with one camera and two PushT action coordinates. Both paths use the same task text, state, sample times and noise.

| Check | Finding |
| --- | --- |
| Expert and projections | All 155 initial parameter tensors matched in value, covering 99,880,992 parameters. The previous run promoted 129 BF16 tensors to FP32. The other 26 were already FP32. |
| Same reference keys and values | Restoring the original dtypes gave identical velocities and 50-action predictions over ten integration steps. The original FP32 conversion gave a maximum absolute plan difference of 0.00449 on the GPU batch. |
| Different keys and values | SmolVLA contextualizes 113 prefix positions through the text stack. Hybrid applies layer-specific projections to the same input tokens and appends three world readouts, for 116 positions. Mean absolute plan difference was 1.0645 in standardized action units on this batch. |
| Loss reduction | The previous denominator included padded times. Across 5,000 rank-local batches, valid times averaged 80.32% of all positions. The new denominator counts valid positions times two. With identical Hybrid predictions, the new scalar loss and gradients for all 155 tensors matched LeRobot's reduction. |
| Schedule | With one scheduler step per optimizer update, [LeRobot](https://github.com/huggingface/lerobot/blob/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/optim/schedulers.py) uses 41 warmup steps for 1,250 updates. The earlier run used 62. The new schedule matched every update within 3 × 10⁻²⁰. |

The GPU batch contained eight PushT examples and 325 valid actions out of 400. A single AdamW check gave finite parameters and optimizer state. With the original text stack, joint training and a cached prefix gave losses of 1.294635 and 1.294500 on GPU, respectively. These two values agreed on CPU. Matching the reduction alone therefore does not establish equivalence of the training paths. Plan differences at initialization do not measure task success. A matched SFT and simulator comparison with the original text stack remains open.

The [opt-in SFT helpers](sft_alignment.py) preserve historical results. For a fresh run, call `match_initial_precision(Policy(assets), Path(assets) / "model.safetensors")` before building DDP or the optimizer. Wrap the resulting actor in `HybridSFT` and use `learning_rate(actor.config, step, total_steps)` at each zero-based update. These helpers retain the experimental Hybrid prefix and require a new run directory.

Run the [offline reference check](check_smol_head.py) with the pinned LeRobot revision above and Transformers 5.22.2. The default input is synthetic. A local `--batch` file can supply tensors named `visual`, `world`, `state`, `action`, `valid`, `noise` and `time`, following the shapes in `synthetic()`. The reference uses the official cached sampler. Transformers 4.57.6 has different semantics for a zero-length cache crop.

```sh
python experiments/smol_path/test_sft_alignment.py -v
HF_HUB_OFFLINE=1 python experiments/smol_path/check_smol_head.py /path/to/assets
```

## Alternating window lengths on four RTX 4090 GPUs

The initial job stopped in the fifth backward pass after visiting 128, 128, 64, 64 and 128 steps. Each worker had 183.62 MiB free when it requested another 204 MiB. A control retained the original arithmetic and released the short graph before the fifth step. It replayed the original four updates and completed the fifth.

The accepted implementation in the trainer uses the approach in [memory.py](memory.py). It keeps the original 8-time projection and final reduction, with recomputation of the characteristic function over two time indices per tile. At global batch 384 and 1024 directions this reduces a single frequency tensor from 204 MiB to 51 MiB. A first attempt at tiling the entire projection was discarded after a 2.82% relative gradient discrepancy on update two. The two recursive graphs use one pool on a single stream. Each graph owns its input buffers and consumes or clones its outputs before the next replay. The rollout tile remains 16 trajectories to preserve dropout sampling. The training BN pass, full batch spectral statistics and temporal gradient paths are unchanged.

The acceptance run used actual cached SO-100 inputs with 96 windows per rank. The lengths were 128, 128, 64, 64, 128, 64, 128, 64, 128. The last four updates reused windows for stress testing. Each of the first five steps matched the control in loss, prediction MSE, full pre-clip gradient vector, parameter vector and parameter delta. All nine steps had identical model digests across the four ranks. These checks are separate from training. The highest sampled device memory use across the test was 22,330 MiB. Device sampling can miss short-lived peaks and excludes uncached video work in this test.

| Window | Warm steps in replay | Compute time per update | Peak allocated by PyTorch |
| --- | --- | --- | --- |
| 128 | 2, 5, 7, 9 | 4.14–4.50 s | 10,799 MiB |
| 64 | 4, 6, 8 | 2.18–2.20 s | 5,845 MiB |

Compute times include gradient capture for the comparison. Initial graph construction took the first update of each shape to 28.57 and 14.59 seconds. Device sampling, allocated tensors and allocator reservations measure different quantities. The first epoch also includes substantial video decode and feature generation. The production run started again from the verified initialization with previously cached features. The first five updates match the acceptance loss and gradient norms. Clipping was active in all five. Update six also completed after uncached input preparation. Its pre-clip gradient norm reached 75.78. This is an engineering check, with no control or stability conclusion.

## Pipeline and tensor parallel prototype

[parallel_hybrid.py](parallel_hybrid.py) splits the eight Hybrid layers after the fourth. Each stage has two tensor ranks. It shards the RWKV feed-forward projections, attention heads and attention MLPs. The three recurrent heads are replicated within a stage. The pipeline transmits the residual, action embeddings, first-layer RWKV values and their adjoints. State remains connected across temporal segments. Microbatches split trajectories along the batch axis. Stage two reassembles the complete batch for the objective.

The layer stack has 14,464,000 parameters. Each stage shard owns 4,379,968 or 4,380,352. The test retains a complete reference on every rank for comparison, so those counts describe shard ownership only. The prototype runs with dropout disabled and an independent terminal loss. It stays separate from formal pretraining, including its BN, spectral losses and policy handoff.

Four CPU processes passed forward, state, gradient and SGD checks on a 9-step example. Four Gloo processes sharing one RTX 3090 Ti additionally exercised the fused BF16 scan with synthetic latent and action inputs, uneven microbatches and 32-step connected segments. The following entries give the worst relative L2 discrepancies across ranks compared to the unpartitioned stack.

| Steps | Outputs | Recurrent state and local cache | Parameter gradients | Action input gradients |
| --- | --- | --- | --- | --- |
| 64 | 0.000596 | 0.00136 | 0.00478 | 0.00628 |
| 128 | 0.000529 | 0.00124 | 0.00469 | 0.00569 |

The single-device check stages messages through CPU memory. Physical four-GPU NCCL performance, peak training memory, dropout equivalence and full-objective learning remain unverified for this prototype.

Run these checks from a checkout with the [Hybrid dependencies](../README.md#environment), compiled vendor extensions and the [stateful CUDA operator](../stateful_cuda/build.sh). The memory test uses synthetic inputs. The four-GPU command requires an idle allocation.

```bash
PYTHONPATH=src python experiments/smol_path/test_memory.py
source experiments/env.sh hybrid
python -m torch.distributed.run --standalone --nproc-per-node=4 ../smol_path/test_parallel.py
python -m torch.distributed.run --standalone --nproc-per-node=4 ../smol_path/test_parallel.py --shared-device --length 128 --segment 32
python -m torch.distributed.run --standalone --nproc-per-node=4 ../smol_path/test_parallel.py --cuda --length 128 --segment 32
```

## Dropout-enabled fallback for the observation-conditioned predictor

[train_parallel.py](train_parallel.py) implements a separate training path. A four-rank step supplies four disjoint microbatches, each containing whole windows. The two pipeline stages own layers 0–3 and 4–7. Two tensor ranks per stage split the output channels of the RWKV feed-forward expansion and the local attention QKV and MLP expansions. They reassemble features before stochastic operations so that dropout consumes the original shapes. Each microbatch carries its own RNG state. The reverse pass recomputes activations with matching masks and propagates gradients through the temporal boundary, the residual, action embeddings and the first RWKV value stream.

Construct `Teacher(model.dynamics)` on every rank after loading the model. Call it with batch-first latent inputs and embedded actions. The returned local readouts replace the dense observation-conditioned pass before the existing global gather and prediction BN. The second return value collects the measured state adjoints during backward. Call `boundary_norm()` collectively after backward. The optimizer must average the four gradients once, with absent contributions treated as zeros in a fixed parameter order. The test below illustrates that reduction. The stage parameters alias the optimizer's storage, so reconstruct the teacher if the model replaces its parameter objects.

The recursive auxiliary loss still uses dense parameters on each data rank. The optimizer and that branch remain replicated. This limits the potential savings to activation storage on the partitioned branch. The same full-batch BN, SIGReg and SADL operations remain outside the pipeline. This design does not pool the four cards into a single address space.

[The training check](test_train_parallel.py) ran on four CPU processes at lengths 8, 4 and 8. Four Gloo processes sharing one RTX 3090 Ti ran the fused BF16 scan on synthetic inputs at lengths 128, 64 and 128. With dropout enabled, the readouts and RNG cursors matched the dense pass at all three lengths. The maximum relative L2 errors were 0.00113 for parameter gradients, 0.00247 for action input gradients and 5.84e-8 for the weights after SGD. A loss on the final token sent gradients back to the first token on both input paths.

A separate trainer integration check used eight synthetic windows, the full objective and eager recursive prediction. Capturing four independent long CUDA graphs exceeded the memory of the shared card. The eager check compared each update against a dense pass from the same model, optimizer and RNG state. It matched total loss, one-step MSE and both auxiliary losses on all three steps. The largest relative errors were 2.61e-7 for the full pre-clip gradient and 6.93e-5 for the parameter delta. Model hashes matched across the four workers after every update. This small test gives no physical four-GPU memory or throughput estimate.

The active global batch 384 run has priority. Only a confirmed new CUDA OOM that terminates that job triggers an isolated nine-update replay on four physical GPUs. The fallback requires the five cached reference batches, identical sample order, the same SIGReg stream, matching replica digests, finite gradients and numerical checks against the dense run. On acceptance it resumes from the last verified epoch, or the original seed if no epoch has been saved. Stress tests never contribute to reported training steps.

```bash
source experiments/env.sh hybrid
python -m torch.distributed.run --standalone --nproc-per-node=4 ../smol_path/test_train_parallel.py
python -m torch.distributed.run --standalone --nproc-per-node=4 ../smol_path/test_train_parallel.py --shared-device --lengths 128 64 128
```

At update 12 of 580 the original four-GPU job completed another return to 128 steps. The update took 4.22 seconds of computation after 216.72 seconds of input preparation. The total training loss was 1.63595. The one-step latent MSE of 0.24939 was still above persistence at 0.02306. All twelve updates triggered clipping at norm 1. The most recent long-window norm decreased from 71.04 to 19.51. No epoch or held-out validation had completed at this point.

### Early gradient warning in the first epoch

Through update 49, the original batch 384 job remained active without an OOM. All 26 long-window and 23 short-window updates triggered clipping. After an initial drop from 2242.82 at update 29 to 543.14 at update 33, the long-window pre-clip norm reached 58192.28 at update 40. The next four long-window norms were 36993.55, 21754.98, 13860.42 and 2175.83. The 64-step peak was 29.61. All recorded training metrics remained finite.

Global norm clipping at 1 scales every parameter gradient. At update 40, the gradient norm of the final direct prediction layer's weight was 0.02511 before clipping, implying about 4.32e-7 after clipping. This estimate refers to the gradient entering the optimizer. The actual parameter update also depends on AdamW state. Isolating the source of the spike requires separate gradient measurements for each loss.

| Training batch, 128 steps | Total loss | Weighted SIGReg | One-step MSE | Persistence | Direct at 128 | Recursive at 128 | H energy | Z energy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 1.63595 | 1.26883 | 0.24939 | 0.02306 | 0.18104 | 0.23385 | 47.99 | 30.84 |
| 23 | 1.42125 | 0.98335 | 0.27565 | 0.02240 | 0.23334 | 0.34279 | 65.65 | 45.74 |
| 33 | 1.34338 | 0.85372 | 0.29629 | 0.02280 | 0.26435 | 0.42074 | 75.59 | 55.46 |
| 40 | 1.26539 | 0.75585 | 0.30377 | 0.02231 | 0.28007 | 0.45054 | 84.09 | 61.50 |
| 49 | 1.24889 | 0.72060 | 0.31005 | 0.02279 | 0.28962 | 0.48778 | 90.07 | 65.92 |

The decrease in weighted SIGReg exceeded the drop in total loss. The sum of the remaining terms rose from 0.36712 to 0.52829 between updates 12 and 49. These observations come from different training batches with changing latent scales. Dividing one-step MSE by the batch's mean centered latent energy per channel (Z energy divided by 192) gives 1.55, 1.16, 1.03, 0.95 and 0.90 respectively. Raw errors increased as the latent scale grew. Persistence still has much lower error on all five batches. At this point the first epoch, held-out spectra and shuffled-action controls were still pending.

## SO-100 held-out validation

The first epoch finished with 58 optimizer updates at global batch 384 and full BPTT. The atomic checkpoint passed the step, optimizer, RNG and file digest checks. All 31 long and 27 short updates triggered gradient clipping. Their respective peak pre-clip norms were 58192.28 and 29.61. The training loop took about 131 minutes including first-pass feature preparation. The cache now covers all 17,239 episodes across the two splits.

Validation uses the training BN running statistics and all 963 long and 646 short held-out windows. The table reports mean latent MSE over time and windows. One-step prediction uses real observations and compares against copying the current latent. Direct and recursive predictions start at the first latent and compare against holding it fixed for the whole window. Action interventions rotate complete control sequences by one window within each evaluation batch. The delta is shuffled minus aligned MSE, so positive values favor aligned actions.

| Epoch | Window | One-step | Persistence | Direct | Recursive | Fixed initial | One-step delta | Direct delta | Recursive delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 64 | 0.31321 | 0.02544 | 0.27295 | 0.50276 | 0.12063 | -0.00000039 | -0.00011997 | +0.00005650 |
| 1 | 128 | 0.31437 | 0.02575 | 0.26775 | 0.49125 | 0.14618 | -0.00000044 | +0.00005123 | -0.00001804 |
| 2 | 64 | 0.18828 | 0.02846 | 0.27695 | 0.34409 | 0.16052 | -0.00000002 | -0.00020683 | -0.00009341 |
| 2 | 128 | 0.19433 | 0.02880 | 0.28724 | 0.36178 | 0.19072 | -0.00000033 | +0.00003164 | -0.00011508 |
| 3 | 64 | 0.10033 | 0.02331 | 0.19999 | 0.31823 | 0.15122 | +0.00000098 | -0.00006499 | +0.00020862 |
| 3 | 128 | 0.11372 | 0.02549 | 0.23796 | 0.41748 | 0.19539 | +0.00000163 | +0.00049725 | -0.00012286 |
| 4 | 64 | 0.08672 | 0.02219 | 0.17347 | 0.29330 | 0.14322 | +0.00000332 | +0.00001899 | +0.00018334 |
| 4 | 128 | 0.09402 | 0.02364 | 0.20982 | 0.34988 | 0.18553 | +0.00000393 | +0.00056786 | +0.00047152 |
| 5 | 64 | 0.07729 | 0.02105 | 0.16004 | 0.25347 | 0.13212 | +0.00000559 | +0.00013276 | +0.00011003 |
| 5 | 128 | 0.07987 | 0.02162 | 0.19601 | 0.29734 | 0.17299 | +0.00000335 | -0.00011407 | +0.00015045 |
| 6 | 64 | 0.07146 | 0.01988 | 0.15181 | 0.27114 | 0.12303 | +0.00000886 | +0.00011559 | +0.00011423 |
| 6 | 128 | 0.07568 | 0.02058 | 0.19059 | 0.29860 | 0.16404 | +0.00000386 | -0.00009038 | +0.00004736 |
| 7 | 64 | 0.06366 | 0.01832 | 0.14271 | 0.22527 | 0.11298 | +0.00000642 | +0.00013957 | +0.00024605 |
| 7 | 128 | 0.07056 | 0.01933 | 0.18277 | 0.27614 | 0.15270 | +0.00000138 | -0.00005367 | -0.00009168 |
| 8 | 64 | 0.05906 | 0.01641 | 0.12868 | 0.19496 | 0.09925 | +0.00000928 | +0.00013141 | +0.00029407 |
| 8 | 128 | 0.06665 | 0.01709 | 0.16428 | 0.26599 | 0.13386 | -0.00000105 | +0.00001808 | -0.00046629 |
| 9 | 64 | 0.05937 | 0.01686 | 0.13407 | 0.19845 | 0.10078 | +0.00000685 | +0.00016254 | +0.00018750 |
| 9 | 128 | 0.06826 | 0.01768 | 0.17830 | 0.27193 | 0.13957 | -0.00000216 | +0.00003692 | -0.00019864 |
| 10 | 64 | 0.05861 | 0.01577 | 0.13076 | 0.19434 | 0.09423 | +0.00000301 | +0.00014115 | -0.00010541 |
| 10 | 128 | 0.06702 | 0.01697 | 0.17304 | 0.27137 | 0.13302 | +0.00000049 | +0.00011863 | +0.00016642 |

Centered energy is the trace of the covariance matrix. Effective rank uses the exponential of entropy after normalizing either covariance eigenvalues or their square roots. The top share is the fraction of centered energy in the largest principal component.

| Epoch | Window | Tensor | Energy | Covariance rank (effective) | Singular-value rank (effective) | Top share |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 64 | H | 83.38 | 35.31 | 138.68 | 23.74% |
| 1 | 64 | Z | 54.74 | 12.33 | 112.78 | 48.66% |
| 1 | 128 | H | 85.36 | 32.05 | 139.51 | 26.38% |
| 1 | 128 | Z | 56.02 | 11.81 | 113.45 | 49.52% |
| 2 | 64 | H | 153.23 | 26.65 | 130.22 | 25.40% |
| 2 | 64 | Z | 90.68 | 8.89 | 91.01 | 44.25% |
| 2 | 128 | H | 157.81 | 24.13 | 130.90 | 28.74% |
| 2 | 128 | Z | 95.24 | 8.23 | 90.92 | 47.12% |
| 3 | 64 | H | 150.80 | 19.65 | 120.94 | 25.97% |
| 3 | 64 | Z | 102.89 | 7.59 | 76.49 | 35.36% |
| 3 | 128 | H | 158.00 | 18.41 | 122.15 | 29.52% |
| 3 | 128 | Z | 108.42 | 7.29 | 77.19 | 39.20% |
| 4 | 64 | H | 153.26 | 17.92 | 117.23 | 26.21% |
| 4 | 64 | Z | 107.47 | 7.47 | 71.10 | 34.59% |
| 4 | 128 | H | 159.35 | 16.54 | 118.52 | 30.68% |
| 4 | 128 | Z | 113.85 | 6.99 | 71.30 | 39.36% |
| 5 | 64 | H | 155.04 | 16.71 | 113.66 | 26.26% |
| 5 | 64 | Z | 107.39 | 7.59 | 66.74 | 31.86% |
| 5 | 128 | H | 160.94 | 15.48 | 114.78 | 29.74% |
| 5 | 128 | Z | 114.64 | 7.21 | 66.40 | 34.42% |
| 6 | 64 | H | 151.54 | 16.51 | 111.70 | 26.80% |
| 6 | 64 | Z | 103.52 | 7.92 | 64.30 | 32.32% |
| 6 | 128 | H | 160.10 | 15.12 | 112.75 | 29.78% |
| 6 | 128 | Z | 111.60 | 7.59 | 64.11 | 32.90% |
| 7 | 64 | H | 147.96 | 15.77 | 109.42 | 26.53% |
| 7 | 64 | Z | 99.77 | 7.98 | 61.94 | 30.35% |
| 7 | 128 | H | 157.25 | 14.52 | 110.72 | 30.48% |
| 7 | 128 | Z | 106.75 | 7.74 | 62.38 | 30.39% |
| 8 | 64 | H | 140.55 | 15.47 | 107.72 | 27.37% |
| 8 | 64 | Z | 91.37 | 8.23 | 61.02 | 30.11% |
| 8 | 128 | H | 148.99 | 14.09 | 109.03 | 30.73% |
| 8 | 128 | Z | 97.25 | 7.89 | 61.48 | 29.19% |
| 9 | 64 | H | 146.84 | 14.96 | 106.55 | 28.55% |
| 9 | 64 | Z | 94.90 | 8.39 | 60.14 | 29.83% |
| 9 | 128 | H | 155.82 | 13.54 | 107.81 | 33.19% |
| 9 | 128 | Z | 100.65 | 8.03 | 60.67 | 28.82% |
| 10 | 64 | H | 144.12 | 14.85 | 105.57 | 28.04% |
| 10 | 64 | Z | 88.39 | 8.75 | 59.95 | 28.91% |
| 10 | 128 | H | 152.94 | 13.45 | 107.07 | 33.29% |
| 10 | 128 | Z | 93.46 | 8.28 | 60.88 | 28.68% |

All 580 pretraining updates and ten full validations completed. The final atomic checkpoint passed step and digest checks. The last 291 updates ran without gradient clipping. On the 128-step windows, encoder energy rose from 85.36 to 152.94 between epochs 1 and 10 while its covariance effective rank fell from 32.05 to 13.45.

The Fast-JEPA-style direct head had lower mean open-loop MSE than recursive prediction in every epoch at both lengths. At epoch 10 the reduction was 32.7% on 64-step windows and 36.2% on 128-step windows. On the same 963 long windows the first forecast slightly favored recursion (0.06189 vs 0.06501), while the final forecast favored the direct head (0.20341 vs 0.32765). This pattern is consistent with less compounding of prediction errors. The fixed-initial baseline still achieved lower mean error, and shuffling actions changed the direct head's mean MSE by less than 0.00015 at either length in the final epoch.

These measurements compare two prediction paths in one jointly trained model. A matched run without the direct training objective would be needed to isolate its effect on the shared representation. Transfer and closed-loop control require their own evaluation.

### Gradient clipping over full epochs

| Epoch | 64 clipped | 64 peak | 128 clipped | 128 peak |
| --- | --- | --- | --- | --- |
| 1 | 27/27 | 29.608 | 31/31 | 58192.281 |
| 2 | 25/27 | 11.747 | 31/31 | 3200.560 |
| 3 | 24/27 | 2.852 | 31/31 | 7.293 |
| 4 | 26/27 | 1.390 | 31/31 | 4.437 |
| 5 | 1/27 | 1.030 | 19/31 | 2.132 |
| 6 | 0/27 | 0.820 | 0/31 | 0.967 |
| 7 | 0/27 | 0.712 | 0/31 | 0.897 |
| 8 | 0/27 | 0.629 | 0/31 | 0.756 |
| 9 | 0/27 | 0.630 | 0/31 | 0.697 |
| 10 | 0/27 | 0.584 | 0/31 | 0.665 |

Use [plot_validation.py](plot_validation.py) with a directory containing the checkpoint receipt, epoch summaries and validation records to regenerate the plots for either window length.

```bash
python experiments/smol_path/plot_validation.py /path/to/run validation.png --length 128
```

## PushT transfer from the final SO-100 checkpoint

The PushT action encoder and transferred world model completed all 264 updates. The first three epochs used 64 steps, the next three used 128, and the final four used 256. Each validation uses the same 111 held-out paths of 512 transitions each. Calibration uses training observations only. The direct predictor receives a new observation at the start of each of eight 64-step windows per path. The recursive predictor rolls out all 512 steps from the first observation. Compare each method against its own fixed-initial baseline in this table.

| Epoch | BN | One-step | Persistence | Direct 64 | Fixed 64 | Recursive 512 | Fixed 512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Raw | 0.05203 | 0.03366 | 0.42390 | 0.56657 | 0.86431 | 1.05844 |
| 1 | Calibrated | 0.04796 | 0.03205 | 0.40055 | 0.53826 | 0.86165 | 1.00175 |
| 2 | Raw | 0.03567 | 0.02629 | 0.36785 | 0.50316 | 0.61723 | 0.97125 |
| 2 | Calibrated | 0.03488 | 0.02648 | 0.37446 | 0.51277 | 0.72148 | 0.99012 |
| 3 | Raw | 0.02951 | 0.02720 | 0.38139 | 0.54821 | 0.57250 | 1.03371 |
| 3 | Calibrated | 0.02901 | 0.02723 | 0.38233 | 0.54955 | 0.58170 | 1.03554 |
| 4 | Raw | 0.02613 | 0.02753 | 0.36134 | 0.54826 | 0.51701 | 1.03143 |
| 4 | Calibrated | 0.02746 | 0.02848 | 0.37510 | 0.56840 | 0.56441 | 1.06962 |
| 5 | Raw | 0.02578 | 0.03080 | 0.38574 | 0.60402 | 0.43561 | 1.11355 |
| 5 | Calibrated | 0.02543 | 0.03014 | 0.37728 | 0.59090 | 0.55571 | 1.09013 |
| 6 | Raw | 0.02511 | 0.03167 | 0.38987 | 0.61673 | 0.48772 | 1.12062 |
| 6 | Calibrated | 0.02466 | 0.03128 | 0.38286 | 0.60826 | 0.61727 | 1.10579 |
| 7 | Raw | 0.02291 | 0.03038 | 0.36461 | 0.58719 | 0.35746 | 1.06473 |
| 7 | Calibrated | 0.02386 | 0.03139 | 0.37638 | 0.60588 | 0.57804 | 1.09927 |
| 8 | Raw | 0.02289 | 0.03192 | 0.37690 | 0.61451 | 0.47933 | 1.10829 |
| 8 | Calibrated | 0.02317 | 0.03194 | 0.37736 | 0.61432 | 0.53178 | 1.10769 |
| 9 | Raw | 0.02262 | 0.03189 | 0.37050 | 0.60888 | 0.42339 | 1.09433 |
| 9 | Calibrated | 0.02346 | 0.03290 | 0.38350 | 0.62892 | 0.66237 | 1.12927 |
| 10 | Raw | 0.02258 | 0.03327 | 0.38315 | 0.63392 | 0.40421 | 1.12907 |
| 10 | Calibrated | 0.02256 | 0.03318 | 0.38200 | 0.63194 | 0.58015 | 1.12543 |

### Same starting observations and first 64 actions

Each row compares the first 64 predictions from the same initial latent on all 111 paths. Neither prediction has observation history. The two fixed-initial error arrays agree pointwise within numerical tolerance. Wins count paths with lower mean squared error for direct prediction than for recursion.

| Epoch | Raw direct | Raw recursive | Raw fixed | Raw wins | Calibrated direct | Calibrated recursive | Calibrated fixed | Calibrated wins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.41771 | 0.50712 | 0.57344 | 78 | 0.39226 | 0.53092 | 0.54320 | 86 |
| 2 | 0.35838 | 0.35685 | 0.50860 | 57 | 0.36542 | 0.40089 | 0.51754 | 66 |
| 3 | 0.36980 | 0.33361 | 0.56426 | 43 | 0.37044 | 0.33488 | 0.56373 | 42 |
| 4 | 0.36800 | 0.29886 | 0.57845 | 27 | 0.38198 | 0.33400 | 0.59840 | 31 |
| 5 | 0.39568 | 0.26217 | 0.64321 | 5 | 0.38787 | 0.32639 | 0.62849 | 34 |
| 6 | 0.40580 | 0.28983 | 0.65829 | 16 | 0.39723 | 0.29913 | 0.64722 | 22 |
| 7 | 0.38736 | 0.24016 | 0.63362 | 6 | 0.39788 | 0.30425 | 0.65126 | 21 |
| 8 | 0.39732 | 0.26216 | 0.66661 | 12 | 0.39724 | 0.29248 | 0.66502 | 25 |
| 9 | 0.39273 | 0.24154 | 0.66005 | 8 | 0.40840 | 0.26791 | 0.68084 | 12 |
| 10 | 0.40391 | 0.24553 | 0.68529 | 8 | 0.40615 | 0.26579 | 0.68287 | 12 |

At epoch 10, calibrated direct predictions improved on a fixed latent on 99 of 111 initial windows. Recursion had lower mean error than direct prediction from epoch 3 onward with both BN variants. The ranking differs from SO-100 pretraining. This comparison measures the two prediction paths of the same jointly trained model. It cannot isolate the contribution of the direct objective to the shared representation.

Across all 888 calibrated windows, direct prediction reduced MSE by 39.55% relative to the fixed-initial baseline. Moving each action sequence to a different held-out path increased one-step, direct and 512-step recursive MSE by 146.10%, 15.33% and 63.15% respectively. Changing BN had little effect on the final one-step MSE, but increased the 512-step recursive MSE from 0.40421 to 0.58015.

### Representation and optimization after adaptation

| Epoch | BN | Feature | Centered energy | Covariance effective rank | Singular-value effective rank | Leading variance share |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Raw | H | 162.57 | 9.74 | 92.45 | 31.92% |
| 1 | Raw | Z | 108.96 | 6.53 | 61.33 | 32.51% |
| 1 | Calibrated | H | 162.57 | 9.74 | 92.45 | 31.92% |
| 1 | Calibrated | Z | 103.48 | 6.53 | 61.29 | 32.30% |
| 10 | Raw | H | 168.83 | 9.27 | 79.19 | 29.36% |
| 10 | Raw | Z | 114.00 | 7.39 | 44.73 | 26.96% |
| 10 | Calibrated | H | 168.83 | 9.27 | 79.19 | 29.36% |
| 10 | Calibrated | Z | 113.79 | 7.40 | 44.77 | 27.35% |

In the last epoch, 10 of 12 updates crossed the gradient clipping threshold of 1. The final checkpoint passed the model, optimizer, step and source checks. The action expert uses the calibrated epoch 10 weights and frozen world readouts. The expert also receives image tokens directly, so its reliance on the world model requires paired closed-loop tests with and without those readouts.

## PushT closed-loop evaluation

The action expert completed 25 SFT epochs with 1,250 optimizer updates. Mean training flow-matching loss fell from 0.53302 in epoch 1 to 0.07597 in epoch 25. One update triggered gradient clipping. The final exported expert matched all 155 tensors in the last SFT checkpoint. The policy uses the frozen world model from adaptation epoch 10 with BN recalibrated on training data.

For each condition, we ran the same 100 PushT starts (seeds 1000 through 1099) with matched policy noise. Success requires the block to cover more than 95% of the target within 300 steps. Mean peak coverage averages the best overlap reached in each episode. The Hybrid updates its history every five actions. The expert samples a new 50-action plan every 50 steps, allowing at most six decisions per episode.

### SFT results

| Condition | Successful episodes | Mean peak coverage | Episodes reaching at least 80% |
| --- | --- | --- | --- |
| Clean | 1/100 | 29.64% | 12/100 |
| History held at zero | 0/100 | 25.07% | 5/100 |
| All world readouts masked | 0/100 | 11.68% | 0/100 |
| Dark | 0/100 | 22.56% | 3/100 |
| Shadow | 0/100 | 12.14% | 0/100 |
| Noise | 0/100 | 13.22% | 0/100 |

Clean success was 1% (95% Wilson interval 0.18% to 5.45%). Only six clean episodes reached 90% coverage. In 19 episodes the block never overlapped the target. No executed action was out of bounds across the six conditions.

With the full policy, mean peak coverage was 4.57 percentage points higher than with zero history and 17.96 points higher than with all three world readouts masked. Exploratory paired 95% bootstrap intervals were 0.74 to 8.59 and 12.80 to 23.45 points respectively (20,000 resamples of the 100 matched starts with NumPy default_rng seed 31025 for each contrast). The success comparisons had only one discordant pair each, giving a two-sided exact McNemar p-value of 1 in both cases.

The coverage differences suggest that the trained policy uses information in its world inputs. The evidence for improved task completion remains inconclusive. Masking changes the expert's input at evaluation time. Isolating the effect of the direct Fast-JEPA-style training loss requires a separately trained control. PPO starts from the saved SFT expert and uses disjoint rollout seeds.

### PPO results at the original 50-action interval

PPO ran 96 iterations with two optimizer updates per iteration. The training rollouts used 3,072 starts disjoint from the evaluation set. The final export matched all 155 expert tensors in the last PPO checkpoint. The recorded actor gradient norm exceeded the clipping threshold of 1 on all 96 recorded second updates, ranging from 103.47 to 335.98. The first update in each iteration was not logged separately. All model and optimizer tensors in both final checkpoints were finite.

| Condition | Successful episodes | Mean peak coverage | Episodes reaching at least 80% | Change in mean peak coverage from SFT (pp) |
| --- | --- | --- | --- | --- |
| Clean | 0/100 | 29.47% | 5/100 | -0.17 |
| History held at zero | 0/100 | 27.82% | 4/100 | +2.75 |
| All world readouts masked | 0/100 | 11.43% | 0/100 | -0.25 |
| Dark | 1/100 | 24.24% | 5/100 | +1.68 |
| Shadow | 0/100 | 12.41% | 0/100 | +0.26 |
| Noise | 0/100 | 14.77% | 0/100 | +1.55 |

With clean images, PPO succeeded on 0 of 100 starts (95% Wilson interval 0% to 3.70%). The mean peak coverage difference from SFT was −0.17 percentage points (paired 95% bootstrap interval −4.03 to +3.57). This run provided no clear evidence of improved clean control at the original execution interval.

Compared with the same PPO policy with its history held at zero, the full policy gained 1.65 points of peak coverage (paired 95% interval −2.36 to +5.72). Compared with masking all world readouts, the gain was 18.04 points (+13.18 to +23.22). Masking removes the current encoder and latent features along with the recurrent readout, so the latter gap cannot be attributed to memory alone. Neither comparison isolates the effect of a world-model training objective.

### Execution period at fixed prediction length

The paired follow-up evaluates the frozen SFT and PPO exports on clean images. Each expert call still generates 50 actions using ten flow integration steps. After executing the first 5, 10, 25 or 50 commands, the actor discards any unused commands and samples a new plan. The Hybrid receives a real observation every five actions and updates its state from executed commands only. The state persists across replans and resets at each episode boundary.

| Commands executed per plan | Maximum decisions in 300 steps | Starts per checkpoint |
| --- | --- | --- |
| 5 | 60 | 100 |
| 10 | 30 | 100 |
| 25 | 12 | 100 |
| 50 | 6 | 100 |

The eight groups use the same ordered seeds 1000 through 1099 and four fixed batches of 25. The two checkpoints alternate at each interval, beginning with the 50-action control. Every shared decision time uses the same sample of flow noise across intervals and checkpoints. Extra calls draw from separate generators keyed by batch and simulator time, preserving the original random stream at steps 0, 50, 100, 150, 200 and 250. The evaluator checks initial observations across all groups and the first 50-action prediction across intervals for each checkpoint. The two reruns at 50 actions are checked against the original clean episodes individually.

[The evaluator](evaluate_periods.py) uses the existing experiment runtime, including its fitted actor, simulator loop and training receipts. It saves atomic per-rank results and verifies the final exports before inference. [The schedule and statistics](action_periods.py) can be tested independently on CPU with PyTorch and NumPy.

```sh
python experiments/smol_path/test_action_periods.py -v
```

The primary outcomes are success within 300 actions at strictly greater than 95% target coverage and the mean of each episode's peak coverage. We compare each shorter interval with the rerun 50-action control within each checkpoint and PPO with SFT at every interval. Paired success differences use the two-sided exact McNemar test. Mean coverage differences use 20,000 paired bootstrap resamples of the shared starts. The intervals and tests are exploratory, with no multiplicity adjustment. Shorter intervals also increase the number of expert calls, so this measures performance at a fixed simulator horizon with varying inference cost.

### Paired interval results

All eight groups completed with the same initial observations and, within each checkpoint, identical first plans across intervals. Both 50-action controls reproduced the original success flags, steps and out-of-bounds counts on all 100 starts. Eight SFT and five PPO peak coverage values differed only at floating-point precision. The largest absolute difference was about 3.33 × 10⁻¹⁶ on the 0–1 scale.

| Checkpoint | Executed actions | Successes | Mean peak coverage | Reached 80% | Decisions per episode | Rollout seconds | Out-of-bounds commands |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SFT | 50 | 1/100 | 29.64% | 12/100 | 5.98 | 17.43 | 0 |
| PPO | 50 | 0/100 | 29.47% | 5/100 | 6.00 | 16.26 | 0 |
| SFT | 25 | 4/100 | 38.98% | 21/100 | 11.85 | 17.75 | 0 |
| PPO | 25 | 5/100 | 39.23% | 23/100 | 11.91 | 17.70 | 9 |
| SFT | 10 | 12/100 | 62.91% | 57/100 | 28.68 | 23.16 | 2 |
| PPO | 10 | 12/100 | 61.08% | 46/100 | 28.65 | 23.25 | 0 |
| SFT | 5 | 10/100 | 53.89% | 39/100 | 57.54 | 32.84 | 0 |
| PPO | 5 | 11/100 | 57.60% | 46/100 | 57.87 | 32.14 | 0 |

Rollout time is the slowest of the four parallel batches of 25 starts. It includes simulation, observation processing and policy inference. The weights were already loaded. Episodes end early on success.

#### Paired differences

Success and mean peak coverage differences are A minus B in percentage points. The two win counts are starts where only A or only B succeeded. Coverage intervals use the same paired starts as the success comparison.

| A versus B | A only | B only | Success Δ | Exact p | Mean peak coverage Δ | 95% coverage interval |
| --- | --- | --- | --- | --- | --- | --- |
| SFT 25 vs 50 | 4 | 1 | +3 | 0.375 | +9.34 | [+4.38, +14.51] |
| SFT 10 vs 50 | 12 | 1 | +11 | 0.003418 | +33.27 | [+25.88, +40.79] |
| SFT 5 vs 50 | 10 | 1 | +9 | 0.01172 | +24.25 | [+16.30, +32.15] |
| PPO 25 vs 50 | 5 | 0 | +5 | 0.0625 | +9.76 | [+4.21, +15.43] |
| PPO 10 vs 50 | 12 | 0 | +12 | 0.0004883 | +31.61 | [+24.34, +38.83] |
| PPO 5 vs 50 | 11 | 0 | +11 | 0.0009766 | +28.13 | [+20.66, +35.43] |
| PPO vs SFT at 50 | 0 | 1 | -1 | 1 | -0.17 | [-4.03, +3.57] |
| PPO vs SFT at 25 | 4 | 3 | +1 | 1 | +0.25 | [-4.65, +5.16] |
| PPO vs SFT at 10 | 9 | 9 | 0 | 1 | -1.83 | [-8.11, +4.40] |
| PPO vs SFT at 5 | 7 | 6 | +1 | 1 | +3.72 | [-3.23, +10.55] |

The primary comparison retains all starts and the original simulator behavior. Across 234,059 executed commands, 11 fell outside the declared coordinate range [0, 512]. These commands occurred in 5 episodes across 5 distinct starts. All 5 episodes ended without success. The simulator passed targets directly to the position controller.

As a sensitivity check, restricting all groups to the same 95 starts with in-range commands in every group left 12 successes at the 10-action interval for each checkpoint. This subset depends on policy behavior. The full 100-start results remain the primary comparison.

#### What changed with shorter intervals

Both checkpoints reached their highest observed success rate and mean peak coverage at 10 actions per plan. Relative to 50 actions, this added 11 SFT successes and 12 PPO successes per 100 starts. At 10 actions, three starts succeeded under both checkpoints and nine additional starts succeeded under each checkpoint separately. These results show no consistent improvement from PPO across the tested intervals.

The 5-action interval roughly doubled expert calls relative to 10. An exploratory comparison of 10 against 5 yielded a two-sided paired success p-value of 0.815 for SFT and 1.0 for PPO. The 10-action interval is a practical candidate for further testing. Its success advantage over 5 remains uncertain.

At the 10-action interval, 44 SFT episodes and 28 PPO episodes reached at least 90% coverage, yet only 12 in each group exceeded 95%. Tracking what happens near the target could help distinguish missed final alignment from failures to reach the target. The experiment evaluates a single trained pair on the same 100 starts. An independent set of starts would be needed to confirm an interval selected on this evaluation.
