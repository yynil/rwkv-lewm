# Original SmolVLA and a frozen Hybrid backbone on PushT

[Verified training curves and simulation results](PROGRESS.md)

[RGB-only PushT expert, matched closed-loop results and camera calibration](opencv_rules/README.md)

[PushT study audit, independent checkpoint, eight-action tests and history resets](PAPER_AUDIT.md)

The [20,000-update replication](STUDY20.md) pairs two seeds at batch 32. See the [20k training curves and closed-loop results](STUDY20_PROGRESS.md).

The [continuation to 40k](STUDY40.md) keeps the original optimizer moments and evaluates both endpoints on fresh starts. See [verified progress and rollout scores](STUDY40_PROGRESS.md).

This comparison starts two copies of the [SmolVLA base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) action expert from the same released weights. Both copies use the same frozen visual tower, pixel-shuffle connector, language embeddings, instruction, state projection structure and flow policy. The task inputs are one camera and two PushT coordinates. The baseline keeps the 16 original text layers. The experiment replaces the text residual path with the [pretrained and adapted Hybrid](../README.md#training-order). Both backbones stay frozen during SFT.

## The layer interface

Both models supply 113 prefix positions comprising 64 visual tokens, 48 text slots including masked padding, and one state token. Each of 16 layers provides BF16 keys and values with five heads of width 64. Both use the original masks, rotary positions, alternating joint and cross attention, and ten-step Euler integration for 50 predicted actions.

The Hybrid has eight blocks of width 192, ordered RRRLRRRL. [LayerReadout](layer_kv.py) captures the residuals after the temporal mixer and after the feed-forward network of each block. A probe uses the current observation, prior recurrent state and zero relative displacement. Its output state is discarded. Only the preceding executed actions advance history. The training cache follows each of the five possible observation phases inside each episode. It never crosses episode boundaries. The cache was checked against independent replay at 275 positions on the four-GPU run, with maximum relative L2 difference below 0.00036.

To map to the width of 960, [TiedReadout](layer_kv.py) uses the transposes of the frozen spatial pooling and token projection matrices. Each of 16 regional residuals conditions its four visual positions. The spatial mean conditions the text and state positions. Residuals are RMS-normalized and scaled by the input token RMS. The original frozen normalization and K/V projections then supply the expert. No additional parameters are optimized. This fixed mapping is an experimental design choice. Matching the expert interface leaves the feature distributions, pretraining data and access to temporal history different. A result measures the complete backbone substitution including its readout.

## Pairing and checks

- The [data](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19) contain 206 demonstrations and 25,650 positions. Each epoch draws a shared permutation and uses 50 complete batches of 512. The remaining 50 positions vary with the epoch.
- Four ranks each process 128 examples per update. Every step feeds the same minibatch, validity mask, noise and flow times to the two models, one after the other. The two optimizers have independent state. Both train exactly 99,880,992 parameters, with 129 BF16 and 26 FP32 parameter tensors.
- Training uses joint prefix and suffix attention. Flow loss is averaged over valid time positions and the two action coordinates on each rank. Both use AdamW, peak learning rate 0.0001, 41 warmup updates, cosine decay, gradient clipping at 10, seed 1000 and 25 epochs. PPO is disabled.
- At initialization, replaying the same 16 original prefix inputs produced exactly equal plans, joint loss and gradients for all 153 expert tensors downstream of the state projection on all four ranks. Both state projection tensors are checked for gradients on the two real paths. The test also checks that a change to one depth affects only that depth's keys and values.
- Every 50 updates, a joint atomic checkpoint contains both models, optimizers and four CPU and CUDA random states. All ranks compare parameter digests. An epoch enters the report only after the checkpoint is reopened and verified.
- After the final exports are verified, both models execute 50 or 10 actions per decision on seeds 1000–1099. All four groups share the same 100 starts and sampling noise at common decision times. The simulator is observed every five actions. The criterion is coverage strictly above 95% within 300 actions. The report also shows mean peak coverage and out-of-bounds commands. Paired comparisons use the two-sided exact McNemar test and 20,000 paired bootstrap samples for coverage. These are exploratory, unadjusted comparisons on a single training seed.

## Reproduction

The public [model loader](models.py) imports [LeRobot at the pinned revision](https://github.com/huggingface/lerobot/tree/9f4476652dc4371618fcbe1607620e2e3b9e46a2) and Transformers 5.22.2. The training environment uses the tensor methods from this revision with local weight loading. The [offline interface check](check_interface.py) uses the official package, the [asset layout](../README.md#portable-checks) and synthetic observations. It does not need a simulator.

```sh
HF_HUB_OFFLINE=1 python experiments/smol_path/paired_kv/check_interface.py /path/to/assets
```

[The four-rank trainer](paired_train.py) integrates with the existing experiment runtime. It requires the local `phase_policy.py` runtime, its frozen world and vision loaders, verified demonstration cache, simulator workers and checkpoint utilities. The private data, runtime services and model artifacts are excluded. Use a dedicated output directory. [The reporter](report.py) reads only JSON receipts and reconstructs the sample order and simulator contrasts.

```sh
torchrun --standalone --nproc-per-node=4 experiments/smol_path/paired_kv/paired_train.py \
  --fresh /path/to/fresh --assets /path/to/assets --output /path/to/paired-run
python experiments/smol_path/paired_kv/report.py /path/to/paired-run --summary /path/to/summary
```
