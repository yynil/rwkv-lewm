# PushT · frozen SmolVLA vision with Hybrid JEPA and Flow

This run replaces the visual backbone of the earlier PushT studies. Only the visual tower from [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) is used. We train a new spatial adapter, the Hybrid world model and separate action policy. There is no initialization from old PushT checkpoints. The language model, multimodal connector and SmolVLA action expert are excluded.

| Component | Parameters | Optimization |
|---|---:|---|
| Visual tower | 86,433,024 | Frozen throughout |
| Adapter, projection, dynamics and INTACT | 17,771,330 | World training |
| Spatial readout and gated Flow actor | 8,562,369 | SFT followed by direct PPO |
| Total | 112,766,723 | Excludes training-only critic and EMA copies |

## Reproduction

Start with the [base setup](../README.md), [fused recurrent extension](../stateful_cuda), [continuous simulator bank](../curriculum), [PushT demonstrations](../pusht_rl) and [V3 dependencies](../pusht_rl_v3). Use the same Transformers 4.57.6 and PyTorch 2.11 environment. Supply the bank via a local symlink named `bank`, the decoded demonstrations via `data`, the two policy code directories via `v2` and `v3`, and any isolated simulation packages via `deps`. Create private `runs`, `logs` and `assets` directories. Run the commands below from this experiment directory with the existing curriculum environment and the current directory, v3, v2 and deps prepended to PYTHONPATH. Disable Python bytecode output.

1. Obtain the pinned model.safetensors above and [SmolVLM2 config.json](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/blob/4cde9d208e19519c36917aa170fffc7e381aa0ad/config.json). Run `python extract.py MODEL CONFIG`. The visual tensor range has a SHA-256 check.
2. Run `python tower.py RANK` once for each rank 0–3 with a single visible SM 8.9 GPU. Every source image is square. Bilinear resize to 512 and scale to [−1,1]. Average each 8×8 patch region into a 4×4×768 grid. Only frozen BF16 features are cached. Cache creation is resumable per file. A change to the extractor requires a fresh cache.
3. After all four receipts, use `python verify.py` for disposable exact checkpoint replay and `python capacity.py` for disposable 128×64 and 128×256 gradient tests. Run `python world.py RANK` followed by `python control.py RANK` independently on each card. Each rank uses a separate output directory. Run `python test_control.py` to exercise SFT replay, perturbations and one PPO update with disposable weights.

## World model

Use the original 1,536 continuous simulator paths of 256 transitions, each with five primitive actions. Training visits all transitions every epoch. Train on 64 steps for three epochs, 128 for three and 256 for four, with batch 128 and 264 optimizer updates. Carry the recurrent matrices, shifts and local KV history within each segment with full BPTT. Reset at segment boundaries. The eight layers are RRRLRRRL with a local window of three. Use the existing curriculum update, including full-batch BN, SIGReg 0.015, SADL 0.01 once on the trainable adapter H, INTACT 0.1 and 0.05, and prediction MSE with target gradients. Each of steps 4, 8, 16, 32 and 64 contributes an additional 0.05 times its rollout MSE.

The four runs vary adapter initialization, dropout and policy seed (1000, 2000, 3000, 4000). They share base dynamics initialization and data schedule (3072) and the independent SIGReg stream seed (49317). This measures partial seed variability. Each update atomically saves model, optimizer, RNG, projection stream and training history. Restore from `world-last.pt` and repeat any missing evaluation.

Every epoch measures all 111 held-out 512-step paths, disjoint by start family. Report raw BN and BN recalibrated on 128 training segments of 64 transitions. Include H/Z spectra, observed one-step versus persistence, latent recursion versus the initial latent, and action sequences shifted across families. The shuffled observed condition feeds the shifted controls throughout. No validation features enter training. The feedback policy can reveal state through actions. This validation distribution differs from expert demonstration windows.

## Policy

The fixed world checkpoint is the train-only calibrated epoch 10. Use all 206 demonstrations (25,650 frames) from [lerobot/pusht](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19). Recompute latents and causal state for every demo offset, reset history per episode and pad only the target tail with the last action in the same episode. The Flow policy receives the frozen spatial grid, Z, recurrent output, pusher position and its past motion and command. The simulation wrapper's legacy pose estimates are discarded. Predict eight targets and execute five to match the world model transition exactly. Flow uses ten Euler steps. Train 20,000 steps with batch 32. Save the final EMA and test before 96 iterations of direct Flow PPO with 32 separate training starts per iteration. The critic receives pusher features, Z and memory. The SFT checkpoint remains immutable.

Use the same 100 fixed test starts (1000–1099) and sampling noise before and after PPO. The episode limit is 300 actions and successful overlap is strictly above 95%. Test clean, 0.6× brightness, a soft half-image shadow and Gaussian pixel noise with standard deviation 25. Test scores never select weights. The demonstration source matches the [PushT SmolVLA study](https://arxiv.org/html/2612.05650v1), with differences in visual adaptation, simulator pretraining, execution horizon and additional PPO data. The 68% comparison is an external reference for clean SFT only.
