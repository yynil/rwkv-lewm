# A fresh Hybrid world model with the SmolVLA front end and action expert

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

The CPU checks use synthetic observations and the actual expert weights. They cover window boundaries, expert gradients, history and masking interventions, and replay of the executed action likelihood with shared noise. The initial distributed training checks also passed on both window lengths. No downstream success rate is available at this point.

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
