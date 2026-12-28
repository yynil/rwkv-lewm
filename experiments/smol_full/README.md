# PushT · Full multi-head attention with SmolVLA vision

This baseline asks whether a compact JEPA system with a pretrained visual tower can reach the published PushT success rate of SmolVLA. It uses the [D training protocol](../smol_d/README.md) with one architectural change. All eight dynamics layers now use [causal multi-head attention](../hybrid/sequence.py) with 16 heads of width 64, RoPE and the complete prefix in every layer. The KV cache resets between segments and simulator episodes. The current action is visible, future observations and actions are masked. There are 104,127,938 world parameters including the 86,433,024 visual parameters. With the 8,562,369 parameter Flow actor, the combined count is 112,690,307 excluding the critic and EMA copies.

## Comparison

* The primary endpoint is success after 20,000 SFT updates on all 206 demonstrations. Use the final joint EMA on 100 fixed clean starts per seed, identifiers 1000–1099. A trial succeeds if coverage exceeds 95% within 300 actions. Report the mean and sample standard deviation across four adapter and policy seeds. Do not select the best seed or checkpoint.
* [The PushT study, Table 3](https://arxiv.org/html/2612.05650v1#S4.SS3) reports 68 ± 5% for SmolVLA with visual adaptation. This is an external target. The JEPA run uses additional simulator trajectories, omits the language model, predicts eight actions and executes five. The paper uses a 50-action chunk and executes eight. A higher point estimate alone cannot establish superiority under matched compute or data.
* Repeat clean and perturbed tests after 96 PPO iterations. Report these separately from SFT. Each stage uses the same starts for clean, 0.6× brightness, partial shadow and Gaussian pixel noise. The policy also receives a spatial feature grid directly. This comparison does not isolate the causal benefit of the JEPA losses.
* Compare to [Hybrid](../../docs/pusht-smol-d/README.md) on paired starts when both finish. Both use the same SmolVLA base visual parameters, shared model initialization where layers match, trajectory order, projection stream, optimizer, precision and training budgets. These four seeds vary adapters, dropout and policy sampling, with shared dynamics initialization.

## Training

The full visual tower is trainable from RGB in world training and SFT. Use 1,536 simulator trajectories, batch 128, 64/128/256 transitions for 3/3/4 epochs, full BPTT, prediction gradients through future targets, full-batch statistics, SIGReg 0.015, SADL 0.01 once, INTACT 0.1 and 0.05, and auxiliary rollout losses at 4/8/16/32/64. Evaluate each epoch over 111 separate 512-step paths with raw and training-only recalibrated BN. SFT uses the calibrated epoch-10 model. Only the Flow actor and critic train in PPO.

Follow the [D setup](../smol_d/README.md). Put this directory and the sibling smol_d directory before the other experiment modules on PYTHONPATH. Create a private runs directory. Execute each rank 0–3 in a separate process with one visible GPU. Use a fresh process for each phase.

```bash
python -B full.py verify "$RANK"
python -B full.py test-policy "$RANK"
python -B full.py world "$RANK"
python -B full.py policy "$RANK"
python -B report_full.py runs REPORT_DIR
```

Verification checks causal prefix invariance, full KV length, gradients through state boundaries and exact replay after saving and restoring a disposable optimizer step. The policy test includes simulator steps with disposable weights. The production run writes its own atomic checkpoints. The parent policy files retain their D protocol tag and bind to this specific Full world checkpoint by hash. The world specification records Full and FFFFFFFF. Use receipts.py on the training host to check completion and final weight hashes.
