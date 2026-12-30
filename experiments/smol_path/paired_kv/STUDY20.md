# PushT frozen-vision replication

[Live experiment snapshots and evaluation curves](STUDY20_PROGRESS.md) · [Reference audit](PAPER_AUDIT.md)

We are testing whether the frozen SmolVLA control approaches the approximately 42% success reported in the [PushT study](https://arxiv.org/html/2612.05650v1#S4.SS2), and whether swapping the frozen prefix backbone changes the result. The study used three training seeds for that control. Here each architecture has two seeds. The vision-tuned 68% result belongs to a separate recipe.

## Fixed design

| Component | Choice |
| --- | --- |
| Workers | One independent optimizer per model and seed, with seeds 1000 and 2000 |
| Initialization | Original [SmolVLA base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) expert and projections in both arms |
| Fixed prefix | Original 16-layer SmolVLA or the [pretrained and adapted Hybrid](README.md) with its frozen residual readout |
| Inputs | One 96×96 camera resized to 512×512, frozen vision tower and connector, PushT training instruction and two state coordinates |
| Training | 206 [PushT demonstrations](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19), 25,650 frames, 32 samples per update, 20,000 updates per policy |
| Trainable parameters | 99,880,992 in the expert and projections, with the original mix of BF16 and FP32 |
| Loss | Flow velocity MSE over valid in-episode actions and both active action dimensions |
| Optimizer | AdamW with the default PyTorch backend selection, β = (0.9, 0.95), ε = 1e-8, weight decay 1e-10 and global gradient norm limit 10 |
| Learning rate | 1,000 warmup updates, peak 0.0001, cosine schedule length 20,000 and floor 0.0000025 |
| Evaluation | 5k, 10k, 15k and 20k updates, 100 fixed starts each, ten environments per batch |
| Decision | 50 actions predicted with ten Euler steps, first eight executed, episode limit 300 steps |

The [training loop](study20.py) starts each fit from the released action weights. It reuses frozen features and causal histories whose ancestry, shape and checksums are checked before training. The previous SFT optimizer and learned weights are excluded. There is no PPO phase or automated hyperparameter search.

Each seed has its own concatenation of shuffled dataset passes. The final 18 frames of each full pass carry into the next batch. Each model receives 640,000 sample positions, or about 24.95 dataset passes. The frozen visual side, task inputs, expert initialization, optimizer settings, flow noise and flow times match within each seed. Digests cover all training indices, validity masks and random draws through each recorded step. Workers may reach a milestone at different wall-clock times.

This run uses the existing offline tensor implementation and cache. It follows the study's sample and update budget. The shuffling procedure, software stack, number of training seeds and evaluation RNG implementation can differ from the authors' run. The previous large-batch experiment also used an explicitly fused AdamW implementation. Treat historical comparisons as descriptive.

## Checks and metrics

Before formal training each worker saves the first update, executes the second update, reloads the first from disk and repeats the second. The parameters, AdamW moments and steps, scores, sampled inputs and RNG states must match exactly. Each worker then resets to the original weights, clears optimizer state and repeats the formal run from step zero.

The first update crossing each dataset boundary produces a full atomic resume checkpoint. The candidate file is synchronized, reopened and checked before replacing `last.pt`. The four evaluation milestones also retain fixed copies via hard links. A restart from an evaluation boundary completes a missing evaluation before advancing. Evaluation uses a separate RNG scope and the [five-phase causal history logic](execute_eight.py). Only observations and controls available at each decision enter the model.

The primary comparison uses the **20,000-update** policies, averaged over training seeds. Earlier checkpoints describe learning. Success requires raw coverage strictly above 95%. Mean peak coverage uses the maximum observed coverage in each episode. The [reporter](study_report.py) checks the shared starting observations and initial noise for every block, computes paired exact success tests, and resamples matched starting states to estimate coverage differences. Repeated evaluations of a start are correlated.

## Reproduce with the existing experiment runtime

The portable launcher uses the same [local runtime and asset prerequisites](README.md) as the previous paired experiment. It needs the previous completed run's cache, manifest and verification records. It runs one fit per worker without DDP gradient averaging. Use a new output directory or the same directory for a verified restart.

```sh
cd experiments/smol_path/paired_kv
torchrun --standalone --nproc-per-node=4 run_study20.py \
  --fresh /path/to/runtime --paired /path/to/previous-paired-run \
  --assets /path/to/smolvla-assets --output /path/to/study-run
python study_report.py /path/to/study-run --output /path/to/report
python -m unittest discover -s . -p "test_*.py"
```

The running experiment adds a local supervisor that checks pairing during the run, protects shared resources and writes a completion receipt after all four workers finish. The portable launcher writes the per-worker receipts. The repository contains aggregate results and code. Model files and individual rollout traces remain local.
