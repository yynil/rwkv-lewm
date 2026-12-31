# PushT reinforcement learning with a frozen Hybrid world model

[Arm D with success-only reward](GROUP_D.md) · [Training and evaluation curves](RL_PROGRESS.md) · [Supervised baseline](../STUDY40_PROGRESS.md)

[Dense reward design](dense/README.md) · [Offline trajectory audit](dense/AUDIT.md)

This experiment asks whether simulator feedback improves the 40,000-step Hybrid policy on PushT. Each pair starts from the same seed-specific supervised checkpoint. The two training seeds are 1000 and 2000. The four processes have independent optimizers.

| Component | PPO | FPO with group advantages |
| --- | --- | --- |
| Updated policy | Original flow expert and projections | Same |
| Score for the executed prefix | Conditional Gaussian log density | Negative flow matching error |
| Advantage | GAE with a learned value head | Relative episode return within the same start |
| Optimizer passes per collection | 2 | 2 |
| Episodes per collection | 8 starts × 4 draws | Same |
| Collection rounds per fit | 96 | 96 |

Both the score and the advantage estimator change between these arms. A difference in closed-loop performance cannot identify the effect of either change alone. The FPO arm borrows the group baseline idea from GRPO. It uses a continuous-action surrogate adapted from [Flow Matching Policy Gradients](https://arxiv.org/pdf/2507.21053#page=3). Its ratio is a proxy for a density ratio.

## Collection and updates

- The vision tower, connector and Hybrid world model remain frozen. No task reward, coverage, simulator pose or privileged goal enters their inputs. The 99,880,992 trainable policy parameters retain the supervised forward dtypes. AdamW uses a new FP32 master copy and fresh moments at the objective change.
- Each policy proposes 50 actions in 10 flow integration steps. The simulator executes up to eight actions and requests a new plan. The world model advances the same five interleaved observation histories as [the supervised evaluation](../execute_eight.py). Environment resets clear all histories.
- Each pair uses identical starting scenes, initial flow noise and Gaussian exploration noise with standard deviation 0.05 in normalized action coordinates. Training starts are disjoint across rounds, training seeds and both evaluation sets. The first round checks equality of executed commands, normalized actions, executed lengths, training coverage traces and rewards before either update. A separate check allows up to 1e-12 absolute difference in each raw double-precision peak coverage. Later rounds allow actions and outcomes to diverge.
- Episode return equals one point for success plus 0.25 times peak coverage minus 0.05 times the fraction of the 300-step horizon consumed. Each decision receives only the increment. Both arms collect 3,072 episodes per fit. Early termination changes the exact number of simulator actions, which is reported separately.
- PPO conditions on the saved initial noise, differentiates through all ten integration steps and uses the joint Gaussian score of only the actually executed actions. Its independent critic sees frozen visual features, world readouts and current agent position. GAE uses discount 1 and trace decay 0.95.
- FPO uses four stratified flow times with common time and noise samples when comparing old and new policies. It scores the sum of half squared errors over the executed XY prefix, averaged over draws. Endpoint padding supplies the remaining input positions. The log ratio is the old error minus the new error. Group returns are centered and divided by the population standard deviation floored at 0.05. Each trajectory carries equal total weight.
- Both arms use a policy learning rate of 5e-7, ratio clipping at 0.2 and gradient norm clipping at 1. PPO fits its critic at 1e-4. The first pass must replay the behavior score within 1e-4. The second pass measures the ratio change. The two kinds of clipping have different meanings.

## Evaluation and recovery

The fixed starts are 1000–1099 at rounds 24, 48, 72 and 96. At round 96 an additional 100 starts, 73000–73099, measure generalization relative to SFT. The latter set was also evaluated in the supervised study. Evaluation removes the extra action jitter and preserves the original flow noise schedule. Success requires coverage strictly above 95%. All runs report mean peak coverage as well.

The primary comparison is the final change from each model's SFT baseline on the reserved starts. Paired bootstrap intervals resample common starts with both trained seeds kept together. Two fits leave training-seed uncertainty largely unmeasured. Exploratory training success, policy loss and proxy clipping cannot establish a gain on these starts.

Checkpoints are written after round 1 and every 12 rounds. A single writer at a time saves a candidate, verifies tensors and optimizer state, and atomically replaces the resume file. Round 1 reloads into a fresh optimizer before proceeding. Evaluation checkpoints are retained separately. Repeating the command with the same output directory restores completed checkpoints. A partially completed collection is regenerated from its round index.

## Running the experiment

Use the same CUDA runtime, local assets, fitted world, simulator workers and completed [40k study](../STUDY40.md). The portable entry point expects the local runtime modules used by the paired experiments. It does not include the weights, training data or host supervision service. The four processes require a shared output directory with working file locks. Keep Python assertions enabled.

```bash
cd experiments/smol_path/paired_kv/rl
python -B test_rl.py
torchrun --standalone --nproc-per-node=4 run_rl.py \
  --fresh "$FRESH" --assets "$ASSETS" --study "$STUDY40" --output "$RL"
python -B rl_report.py "$STUDY40" "$RL" --output "$REPORT"
```

The reporting command validates local records before exporting aggregate results. Individual episodes and checkpoints stay local.
