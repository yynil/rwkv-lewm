# Paired execution on additional GPUs

These optional workers accelerate the eight-layer PushT experiments. The original ablation service owns training, final reporting and completion. The length supervisor still requires the complete ablation, controls and frozen probes. Never run a second trainer against an active run directory.

## Ablation evaluation

The first 32 of 111 ordered cases stay on the training host. The other 79 are divided into 20 batches on four 4090s. Every case uses one GPU for all seven controller comparisons. The last batch has three cases. The original indices, seeds, CEM proposal budget, action ranking bank and lighting transformation are retained. Frozen probes use a separate device per model. Evaluation hardware now varies by case for control and by arm for probes. Completion requires identical A/C CEM results, frozen scores and transfer metrics. This does not rule out hardware effects on B.

The optional supervisor uses SSH, rsync, tmux and Linux atomic directory publication. Set `PUSHT_SSH_TARGET` and `PUSHT_REMOTE_ROOT` privately on the scheduling host. Both checkouts need identical sources, datasets and environment versions, with native libraries built for their own GPU architecture. Prepare `logs`, `results` and `stage` under this directory. On the remote host, stage the ablation config, three epoch 8 calibrated checkpoints, and the earlier Hybrid controller bank (`tasks.json` and `ranking.npz`). Check the TwoRoom data files against the source host with SHA-256 before creating `results/tworoom.verified`. Copy the remote cap16 CUDA acceptance record to `experiments/length/results/remote/cuda-16.json` on the scheduler.

Run the following checks from the remote checkout root on idle devices. Wait for all four controller checks to finish before running the probe check.

```bash
for i in 0 1 2 3; do bash experiments/parallel/spawn.sh verify "$i" & done
wait
bash experiments/parallel/spawn.sh smoke 3
```

Copy the resulting `proof-08` and `frozen-08` directories into the scheduler's parallel results directory. Run `python -B experiments/parallel/collect.py` to check these fixtures, then supervise `python -B experiments/parallel/coordinator.py` as a single background process. It transfers epoch 10 weights only after the corresponding raw and recalibrated validations. It installs complete groups only if the original evaluator has yet to create the destination. An accepted directory contains an extra `execution.json` with provenance. The original evaluator handles late or missing groups. Epoch 8 fixtures never enter final scores.

## Length training

On the remote host, run `(source experiments/length/env.sh && python -u ../parallel/paired_train.py verify)` after the single-device CUDA acceptance. This uses two real batch-128 fixtures, verifies the per-arm metrics and compares the fingerprint of the models, optimizers and random generators before and after replay with the serial reference. The test checkpoint lives in a temporary directory.

The cap16 supervisor checks for this proof and idle devices 0, 1 and 2 before selecting parallel execution. Otherwise it keeps the original single-device path. Each process updates one architecture on the same entire packed batch. CPU and CUDA RNG states are broadcast and SIGReg stream positions are checked at every step. The Hybrid process gathers all three states before each atomic checkpoint. Validation uses the original per-model routine. The shared checkpoint format supports serial recovery. The cap8 schedule and common-device extrapolation evaluation stay unchanged.

On the installed system the second acceptance batch took 8.88 s in parallel and 9.36 s on replay. The serial reference recorded 24.80 s summed over three model updates. The parallel interval includes batch sharing and synchronization. These timings exclude data loading, checkpoint writes and validation. The test used a single batch for this comparison.

Run `python -B experiments/parallel/test_parallel.py` and `python -B experiments/length/test_handoff.py` for CPU checks without starting jobs. The exported paths differ from the live installation. Production data, host configuration, native libraries, weights and execution records are excluded.
