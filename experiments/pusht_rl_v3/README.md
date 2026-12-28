# PushT V3 · Flow policy capacity and direct PPO

[Results and queue status](../../docs/pusht-flow-v3/README.md) · [V2 data and simulator](../pusht_rl/README.md)

Does a larger decision head make better use of the Hybrid model's visual and temporal features? Does updating the policy itself help closed-loop control after supervised training? We use the same calibrated eight-layer Hybrid 3∶1 (RRRLRRRL) trained with SADL and INTACT. We reuse V2 luminance-based pose estimation from RGB, previous commands, pusher coordinates and fixed goal geometry. The policy receives no simulator block state. Every episode starts with empty memory.

| Arm | SFT parameters | Visual + history embedding | Residual width × depth | Feature weights | Adapted readouts |
|---|---:|---:|---:|---|---|
| A | 1,277,056 | 48 | 384 × 3 | V2, fixed 0.25 | None |
| B | 1,440,179 | 192 | 384 × 3 | Learned | None |
| C | 8,242,483 | 192 | 768 × 5 | Learned | None |
| D | 25,973,491 | 384 | 1024 × 6 | Learned | None |
| E | 9,328,563 | 192 | 768 × 5 | Learned | Visual and temporal |
| F | 27,059,571 | 384 | 1024 × 6 | Learned | Visual and temporal |

A freshly trains the V2 control. B–F use three input-dependent gates on geometry, vision and history. Each gate starts at one and uses twice the sigmoid of a linear projection of the concatenated per-stream normalized features. B vs A changes both embedding capacity and gating. This comparison alone cannot isolate their effects. C vs B and D vs C measure further scaling. E vs C and F vs D isolate readout adaptation.

For E and F we cache the inputs to the final ViT and Hybrid feed-forward readouts. We train copies of those feed-forward layers and output normalizations at 1/30 of the head learning rate. The projector stays fixed. Add the difference between the trainable and frozen copies to the original V2 features, masking absent history. This preserves the initial policy and permits the same causal input cache online and offline. The recurrent and attention state transitions remain frozen. There is no end-to-end tuning of history. A single shared backbone limits interpretation of variation across seeds.

## Pairing, selection and evaluation

- Use all 206 LeRobot PushT demonstrations, 25,650 frames, with [the V2 snapshot and simulator versions](../pusht_rl/README.md). Fit each arm for 20,000 AdamW updates per seed with batch 64, weight decay 0.001, 500-step warmup, cosine decay from 0.0003 to 0.00003, gradient clipping at 5 and EMA. Each sample predicts eight commands with conditional flow matching. Training seeds are 1000, 2000, 3000 and 4000. All arms share minibatch indices, flow times, Gaussian draws and geometry augmentation by seed. Hash each interval and compare before selection. Verify identical head initialization for C/E and D/F. Parameter shapes differ across sizes.
- Score the final EMA checkpoint in gym-pusht. A success requires coverage strictly above 95% within 300 actions. Report success separately from mean peak coverage. Use matched simulator starts and matched Flow noise across policies.
- Evaluate all 24 SFT policies on 100 screening starts (82000–82099) and 100 fixed test starts (1000–1099). Rank arms only by total screening successes across four seeds. Break ties alphabetically. Require complete paired records and checkpoint digests before launching any RL. Select two arms, retaining all four seeds for each. The test panel has been used in earlier experiments, so the design is exploratory.
- For each selected policy, load its own SFT checkpoint. Freeze the readouts. Update the Flow policy, including any gates, through all ten Euler steps. Condition on the sampled standard normal Flow input. For training only, sample an additional Gaussian around the resulting normalized action chunk with standard deviation 0.10. Compute likelihood ratios before clipping workspace commands. The Flow input distribution stays fixed. Evaluation uses the original sampler without additional exploration. This differs from V2's PPO over the initial noise.
- Optimize the clipped surrogate (0.2) with four passes per update, minibatches up to 256, actor LR 0.000002 and critic LR 0.001. Use GAE (0.99, 0.95), V2 rewards, a 0.1 demonstration loss and a 0.01 conditional Gaussian KL penalty to the frozen SFT policy. Run 96 updates of 32 fresh episodes per policy using common environment seeds beginning at 200000. Count actual training actions. Monitor every 16 updates on 32 starts (81000–81031). Repeat the 100-start test only after the final update.
- Compare paired outcomes at fixed starts within training seed. Report the mean and sample SD across seeds and count flips in both directions. These are repeated starts. A single high score cannot establish superiority over the [68% reference](https://arxiv.org/html/2612.05650v1#S4). Pretraining, geometric features and online budgets differ.

## Running and resuming

Use the Python 3.11 environment and completed V2 feature preparation from the [previous protocol](../pusht_rl/README.md). The code checks the original data, model, feature cache and V2 code fingerprints. Keep those inputs unchanged. A separately generated cache can have different serialization. Review fingerprints before using new artifacts in a separate run.

From the checkout root, set V2_HOME to the directory containing V2 code, data and dependencies. Choose an empty V3 directory outside the checkout. The following setup assumes Bash.

```bash
export LEWM_ROOT="$PWD" RL_HOME="$HOME/projects/pusht-hybrid-rl-v3"
export V2_HOME="$HOME/projects/pusht-hybrid-rl-v2" V2_CODE="$HOME/projects/pusht-hybrid-rl-v2/code"
export CUDA_VISIBLE_DEVICES=''
mkdir "$RL_HOME" && mkdir "$RL_HOME"/{data,logs,runs}
cp -R experiments/pusht_rl_v3 "$RL_HOME/code"
ln -s "$V2_HOME/deps" "$RL_HOME/deps"
for f in cal-10-B.pt features.pt train.npz rgb.bin; do
    ln -s "$V2_HOME/data/$f" "$RL_HOME/data/$f"
done
bash "$RL_HOME/code/launch.sh" code/test_queue.py
bash "$RL_HOME/code/launch.sh" code/verify_v3.py
mkdir -p experiments/parallel/logs
bash "$RL_HOME/code/launch.sh" code/dispatch.py
```

The coordinator is specific to a shared host running the cap-16 length experiment. It requires that experiment's epoch-10 completion and progress receipts at step 1170. It considers only GPUs 0–2, checks for an idle RTX 4090 repeatedly, locks each device and passes one UUID to each child. GPU 3 stays reserved. CUDA acceptance must pass before training begins. This includes a checkpoint replay and exact agreement with the V2 visual and temporal cache. For unattended operation configure paths in the supplied user service template and run it in place of the foreground coordinator.

Checkpoints under `runs/<arm>/<seed>/` use atomic replacement with file and directory sync. SFT saves at steps 1, 100 and every 500 thereafter. PPO saves at update 1 and every fourth update. The two stages keep separate last and final files. Resume the same coordinator with unchanged code and inputs. The last files contain optimizer and RNG state. Incomplete intervals replay from the last checkpoint. SFT final files contain EMA weights and stay unchanged during PPO. The selection receipt binds every SFT parent digest. A final completion receipt requires all eight PPO results.

With Matplotlib installed, run `python code/report_v3.py . output` from the V3 directory to create the aggregate report. Use the previous replay script on a seed directory to view starts 1000, 1007, 1013 and 1019. Weights, inputs, individual rollouts and videos remain outside this repository.
