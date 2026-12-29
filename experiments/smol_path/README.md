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
