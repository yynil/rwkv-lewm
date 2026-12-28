# PushT · 256 px paired Full Attention and Hybrid

[Progress and curves](../../docs/pusht-smol256/README.md) · [Full Attention](../smol_full/README.md) · [Hybrid protocol](../smol_d/README.md)

The 512 px runs are paused. Each 256 px arm starts afresh from the same pinned SmolVLA visual tower. The experiment changes the input size throughout world training, BN calibration, SFT, demonstration re-encoding and online control. The vision transformer uses its native position lookup at 16×16 patches. Mean pooling within 4×4 patch blocks preserves a grid of 16 spatial vectors of width 768.

## Pairing

Full uses eight causal attention layers. Hybrid uses RRRLRRRL with six fused stateful RWKV-v7 blocks and two local attention blocks of window three. Shared parameters, including the two matching attention layers, are checked at initialization. The four seeds 1000, 2000, 3000 and 4000 vary the spatial adapter and policy sampling. They share the dynamics seed, so results describe variability over these four runs. The paired audit checks the configuration, ordered sample IDs, length and rollout anchor of every common batch.

Both arms use 1,536 simulator paths, batch 128, lengths 64/128/256 for 3/3/4 epochs, 264 updates and full BPTT within each window. The entire visual tower trains in FP32 with BF16 autocast at a learning rate of 1e-5. All 197 visual tensors are checked for changes on the first update of each epoch. Chunk size 16 applies only to visual replay. Batch statistics, future-target gradients, SIGReg 0.015, SADL 0.01, INTACT and multiscale losses follow the [parent trainer](../smol_d/training.py). Each epoch uses 111 held-out paths with 512 transitions, raw BN and training-only recalibration.

SFT uses the calibrated world checkpoint from epoch 10 and updates the full tower and Flow actor on all 206 demonstrations. The primary endpoint is the final joint EMA at 20,000 SFT updates. PPO then freezes the adapted vision and world model and trains the actor and critic for 96 iterations. Evaluate both stages on starts 1000 through 1099 under clean, dim, partial-shadow and Gaussian-noise conditions. Predict eight actions and execute five. Success requires more than 95% coverage within 300 actions. Report seed-wise success, sample SD and matched wins and losses. Resolution comparisons require completed evaluation on both sides.

## Run

Use the pinned data and environment from the parent experiment. Add this folder, smol_full, smol_d, smol_hybrid and its v3, v2 and deps directories to the curriculum PYTHONPATH. Create full/runs and hybrid/runs. Set one visible GPU per process. Run the following with ARM set to full or hybrid and RANK from 0 to 3. Use separate invocations for each stage.

```bash
python -B paired256.py "$ARM" verify "$RANK"
python -B paired256.py "$ARM" world "$RANK"
python -B paired256.py "$ARM" test-policy "$RANK"
python -B paired256.py "$ARM" policy "$RANK"
python -B compare256.py
python -B report256.py REPORT_DIR
python -B test_compare256.py
```

Verification uses disposable parameters. World and policy training resume their own atomic checkpoints. Timing files separate batch preparation and training from the synchronous save. The report excludes each epoch's first update and uses RTX 4090 samples. The audit checks final weight hashes on the training host. Keep private data, per-start outcomes and weights outside public reports.
