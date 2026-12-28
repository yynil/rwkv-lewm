# Meta-World control probe on Ubuntu

This is a simulation experiment with four task-specific behavior-cloning heads. The dynamics come from the calibrated epoch 10 PushT Hybrid B model (eight layers, RRRL twice). The original PushT controller cannot issue four-dimensional Sawyer commands. We freeze the dynamics, project engineered geometry and the last executed action into 192 channels with fixed seeded matrices, and fit an MLP on the final hidden state. Each step outputs a 3D end-effector delta and one gripper command.

## Observations and evaluation

The state probe uses simulator coordinates, including relevant objects and the prescribed goal. It uses no expert actions at test time. This is a privileged-state experiment with new demonstrations, one training seed and a separate readout for each task. It does not measure zero-shot performance, the effect of pretraining, or physical robot reliability.

Each task has 64 training seeds (25000–25063) and 20 disjoint test seeds (27000–27019). We collect noisy script-driven demonstrations, with the clipped expert action as label, and keep failed demonstrations. Each head trains for a fixed 48 epochs. We evaluate checkpoints 0, 1, 4, 12, 24 and 48 with the same starts, plus the expert and a final-head variant that clears recurrent and attention state every step. The reset control retains the last executed action. The step budgets are 150 for reach, push and pick-place, and 200 for stick-push. Count the first Meta-World success signal. The repeated checkpoint results are descriptive.

The additional push probe uses the original frozen ViT-Tiny CLS vector from a 224-pixel view, hand state and commanded goal to estimate the puck offset with kernel ridge regression. Its 1,061 training frames come only from the training demonstrations. It uses a fixed puck height estimated from training. The simulator's true test puck position is logged after action selection for scoring. The controller receives the estimated puck position. This is a camera-assisted controller with proprioception and a specified goal.

## Local reproduction

Use a fresh checkout with the original PushT environment prepared as described in the parent README. Place the calibrated B checkpoint in the ablation run directory. The bridge runs under the existing PushT environment. It checks CPU equivalence on three batch sizes and eight sequential steps. The remaining commands run under two separate Python 3.12 environments with CPU PyTorch, Mesa EGL and no CUDA visibility. The tested machine used Ubuntu 26.04, FFmpeg with libx264, Lato and Droid Sans Fallback. LeRobot is pinned to [9f44766](https://github.com/huggingface/lerobot/tree/9f4476652dc4371618fcbe1607620e2e3b9e46a2).

Run from the directory containing this file. The install script requires uv, curl and tar. The LIBERO integration downloads simulator assets on first use.

```bash
bash install.sh
bash bridge.sh export_core.py
bash run.sh smoke.py
bash run.sh world.py
bash run.sh control.py
bash run.sh evaluate.py
bash run.sh record.py
bash run.sh camera.py
bash run.sh other.py AlohaTransferCube-v0 AlohaInsertion-v0
bash run_libero.sh other.py libero_spatial libero_10 robocerebra
bash run.sh verify.py
bash run.sh movie.py
bash run.sh movie.py vision
bash run.sh report.py
```

Open `outputs/MetaWorld.html` locally to review the five embedded silent videos, scores and simulator checks. The combined MP4 shows the first held-out seed for every task. Videos run at 24 simulator steps per second. Completed scenes hold their terminal frame. Fast evaluation skips image rendering in state-only rollouts and uses the same underlying MuJoCo tasks. Replay checks compare the first seed with the full LeRobot wrapper. Recorded test starts, trajectory lengths and outcomes must match.

Checkpoints are saved atomically under `checkpoints/<task>/`. The scripts reuse existing demonstration files, camera predictions and recorded frames. Use a separate run directory when changing the protocol. Environment checks for LIBERO, its RoboCerebra camera mapping and ALOHA only test reset, image rendering and 12 simple actions. They use no trained controller. RoboCerebra uses the same LIBERO-10 simulator scenario. LIBERO checks use simulator resets without the benchmark initialization bank.
