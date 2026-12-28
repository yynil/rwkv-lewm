# Hybrid control on standard PushT

[Current results](../../docs/pusht-flow/README.md) · [Benchmark paper, section 4](https://arxiv.org/html/2612.05650v1#S4) · [Authors' environment](https://github.com/nellopai/pusht-vla/blob/65f9c159419132a76678bc2dd4c3cf6fbfefd505/requirements-lock.txt) · [LeRobot demonstrations](https://huggingface.co/datasets/lerobot/pusht/tree/7628202a2180972f291ba1bc6723834921e72c19)

The goal is to reach 68% success, the published four-seed mean for SmolVLA with vision adaptation. We do not train or execute a VLA. The paper reports a standard deviation of 5 points across seeds. A single result above 68% does not establish superiority.

## Evaluation protocol and revised schedule

- Stock gym-pusht 0.1.8, Gymnasium 1.4.0, pygame 2.6.1, pymunk 6.11.1 and Shapely 2.2.0. Each evaluation runs seeds 1000–1099, each for at most 300 actions at 10 Hz. The simulator counts the first overlap strictly above 95%. Report success and mean maximum coverage, including failures. This fixed goal differs from the variable future-frame goals in the length study.
- V1 runs seed 1000 only. After the first SFT evaluation revealed a preprocessing concern, the other three V1 seeds were cancelled. V2 trains the action head with four seeds (1000, 2000, 3000, 4000), all using the same frozen backbone. Compare the two preprocessing methods only on the common seed 1000. Test at SFT step 20000 and PPO update 96. The 100 held-out starts are never used for fitting, early stopping or selecting checkpoints. Both tests use the same noise streams. The separate 32-start monitoring panel uses seeds 81000–81031. PPO collects 32 new episodes per update using consecutive seeds beginning at 200000, at most 921600 actions per policy seed.
- The pretrained model is the calibrated epoch-10 B checkpoint from the eight-layer joint SADL + INTACT ablation. It learned from 14948 PushT trajectories in another protocol. The new policy has access to a 96×96 RGB observation and pusher XY. No block state, expert commands or simulator information fields enter its action computation. A task-specific color mask and T-shape moments estimate block pose from RGB. The goal geometry is fixed. The input includes image differences via pose and pusher velocity, the previous target, frozen ViT projections, and history from the Hybrid (RRRLRRRL). Recurrent memory and local attention reset on each new episode. Eight executed targets become five uniformly spread relative commands at indices 0, 2, 4, 5, 7 to fit the old action encoder.
- Offline SFT uses all 206 demonstrations (25650 frames), forming causal stride-eight histories at each offset. Target padding replicates only the same episode's final command. Fit the 1.28M parameter conditional flow head with batch 64, AdamW, a warmup and cosine decay, and EMA. A 10-step flow sampler generates eight absolute position commands per decision.
- RL fixes both the flow and backbone. PPO learns a state-dependent Gaussian over the sampler's 16-dimensional input noise and a value function. Zero mean and unit scale reproduce the SFT sampler initially. The reward sums twice the change in end-of-chunk coverage (zero change on the first chunk), improvements in best coverage, a success bonus of 3, and a cost of 0.003 per action. PPO uses GAE (0.99, 0.95), four epochs, clip 0.2, minibatches up to 256 and a 0.01 KL penalty toward the initial Gaussian. All terminal and padded transitions are masked appropriately for bootstrap. Simulator rewards are available only after actions.
- Pretraining, engineered geometry, extra online steps, the batch size and the inference implementation differ from the VLA study. This comparison measures task performance. It cannot isolate the effect of the backbone, language, pretraining, or compute efficiency. There is one pretrained checkpoint. Across-policy variation excludes backbone training variability.

## Reproduction

Prepare the [base experiment](../README.md) and an isolated working directory. Supply the original calibrated checkpoint as `data/cal-10-B.pt`. Its SHA-256 is recorded in `features.py`. No weights or videos are committed. A separately trained checkpoint needs an explicitly updated fingerprint and an empty working directory. Use Python 3.11 and the existing PyTorch 2.11 GPU environment. Preparation also needs PyArrow, NumPy and FFmpeg. Run from the checkout root.

```bash
export LEWM_ROOT="$PWD" RL_HOME="$PWD/local3090/pusht_rl" RL_GPU=3
mkdir -p "$RL_HOME/data" "$RL_HOME/logs"
cp -R experiments/pusht_rl "$RL_HOME/code"
touch "$RL_HOME/first-seed-only"
uv pip install --python .venv/bin/python --target "$RL_HOME/deps" gym-pusht==0.1.8 gymnasium==1.4.0 pygame==2.6.1 pymunk==6.11.1 shapely==2.2.0 numpy==2.4.6 opencv-python==4.14.0.94
(cd "$RL_HOME" && python3 code/prepare.py)
CUDA_VISIBLE_DEVICES='' bash "$RL_HOME/code/run.sh" "$RL_HOME/code/check.py"
bash "$RL_HOME/code/free.sh" preflight.py cuda
bash "$RL_HOME/code/queue.sh"
python3 experiments/pusht_rl/report.py "$RL_HOME/runs" docs/pusht-flow
python3 experiments/pusht_rl/replay.py "$RL_HOME/runs/1000"
```

The GPU preflight targets an idle RTX 4090. The queue serializes seeds, checks free memory, disk and GPU activity and uses advisory locks. It can run as a user service with the three environment settings above. Each stage resumes from its own atomic checkpoint under `runs/<seed>/`, including optimizer state, step, training metrics and RNG states. PPO checkpoints are taken at update boundaries. Interrupted collections restart from their original seeds. Only a completed test result followed by `complete.json` closes a seed. The replay tool shows test starts 1000, 1007, 1013 and 1019 in reading order, holding the last frame after termination.

## Separate visual preprocessing run

The first SFT result motivated an investigation of visual preprocessing. V1 uses RGB thresholds. V2 thresholds luminance and retains the largest connected component. On all 25444 adjacent within-episode pairs in the demonstration videos, the number of estimated angle changes above 45 degrees falls from 142 to zero. No demonstration has ground-truth angles here. This is a continuity check.

With 250 independent simulator resets (520000–520249), raw RGB median angular errors are 0.19° and 0.21° respectively. Re-encoding those frames as an AV1 stress test gives 17.23° and 0.23°. The stress test is a proxy for compression, with different scene transitions from a demonstration. It does not measure control success. The evaluation protocol and PPO budget are the same for both versions. The preprocessing variant is exploratory because it was proposed after seeing the first SFT test. Report it separately and use fresh starts for confirmation before drawing a strong comparison.

Run `python3 experiments/pusht_rl/variant.py "$RL_HOME" "$RL_HOME-v2"` to prepare an isolated directory sharing only the input demonstrations, backbone and dependencies. Set `RL_HOME` to the new directory, rerun the CPU check and GPU preflight, then run the queue. Use `check_vision.py` with the same wrapper for the compression experiment. Write variant reports to `docs/pusht-flow-v2`. The two versions must never share cached features or training checkpoints.

For automatic handoff, prepare V2 with the command above while V1 is running. From the original checkout with the original V1 environment variables, launch the following command in a separate user service.

```bash
RL_HOME="$RL_HOME-v2" bash "$RL_HOME-v2/code/after.sh"
```

The waiting service verifies V1 seed 1000, all 96 PPO updates and the exact 100 start IDs for both tests. It waits for the V1 queue lock to be released before GPU preflight. The marker belongs only in V1. The queue and individual launches both check it, including launches from an older queue process. Test with `python3 experiments/pusht_rl/test_queue.py` on CPU.
