# PushT · 256 px paired Full Attention and Hybrid

[Progress and curves](../../docs/pusht-smol256/README.md) · [Full Attention](../smol_full/README.md) · [Hybrid protocol](../smol_d/README.md)

The 512 px runs are paused. Each 256 px arm starts afresh from the same pinned SmolVLA visual tower. The experiment changes the input size throughout world training, BN calibration, SFT, demonstration re-encoding and online control. The vision transformer uses its native position lookup at 16×16 patches. Mean pooling within 4×4 patch blocks preserves a grid of 16 spatial vectors of width 768.

## Active queue

Finish the two in-flight world seeds per model and then run the [seed 1000 SADL screen](sadl_screen/README.md) across both models at 0.03 and 0.10. Further seeds, SFT and PPO are on hold. Control stages below describe the deferred protocol.

## Pairing

Full uses eight causal attention layers. Hybrid uses RRRLRRRL with six fused stateful RWKV-v7 blocks and two local attention blocks of window three. Shared parameters, including the two matching attention layers, are checked at initialization. The four seeds 1000, 2000, 3000 and 4000 vary the spatial adapter and policy sampling. They share the dynamics seed, so results describe variability over these four runs. The paired audit checks the configuration, ordered sample IDs, length and rollout anchor of every common batch.

Both arms use 1,536 simulator paths, batch 128, lengths 64/128/256 for 3/3/4 epochs, 264 updates and full BPTT within each window. The entire visual tower trains in FP32 with BF16 autocast at a learning rate of 1e-5. All 197 visual tensors are checked for changes on the first update of each epoch. Visual chunking applies to frame encoding and its backward replay before and after the full-batch loss. Batch statistics, future-target gradients, SIGReg 0.015, SADL 0.01, INTACT and multiscale losses follow the [parent trainer](../smol_d/training.py). Each epoch uses 111 held-out paths with 512 transitions, raw BN and training-only recalibration.

SFT uses the calibrated world checkpoint from epoch 10 and updates the full tower and Flow actor on all 206 demonstrations. The primary endpoint is the final joint EMA at 20,000 SFT updates. PPO then freezes the adapted vision and world model and trains the actor and critic for 96 iterations. Evaluate both stages on starts 1000 through 1099 under clean, dim, partial-shadow and Gaussian-noise conditions. Predict eight actions and execute five. Success requires more than 95% coverage within 300 actions. Report seed-wise success, sample SD and matched wins and losses. Resolution comparisons require completed evaluation on both sides.

## Execution change

All seeds use 16-frame visual chunks through update 9. From update 10 the world trainer uses 64 frames and caches integer patch position indices for the fixed unpadded 256 px grid. The embedding lookup uses the current trainable weights on every forward. SFT uses the same 64-frame chunks. Inference keeps its original batch grouping. The cache is rebuilt inside the process and is absent from model checkpoints.

The first two seed pairs reached update 9 with the original runner. The new runner accepts that exact parent configuration only at this boundary and preserves the AdamW state, CPU and CUDA random streams, SIGReg stream and sample cursor. Later restores require the new configuration. For these four jobs a separate disposable update from the identical checkpoint records original-path metrics on batch 10. Only the new-path update advances the run. The timing table omits that transition and separates the two chunk sizes. Matched 512 px timings use the common chunk of 16.

The cache test compares outputs and all visual gradients to the uncached implementation at the same chunk size for 64 and 7 frames. Changing the chunk itself can change floating-point results. The paired batch check measures that difference at the transition. It cannot determine downstream success.

## Run

Use the pinned data and environment from the parent experiment. Add this folder, smol_full, smol_d, smol_hybrid and its v3, v2 and deps directories to the curriculum PYTHONPATH. Create full/runs and hybrid/runs. Set one visible GPU per process. Run the following with ARM set to full or hybrid and RANK from 0 to 3. Use separate invocations for each stage.

```bash
python -B paired256.py "$ARM" verify "$RANK"
python -B fast256.py "$ARM" cache "$RANK"
python -B fast256.py "$ARM" world "$RANK"
python -B fast256.py "$ARM" test-policy "$RANK"
python -B fast256.py "$ARM" policy "$RANK"
python -B compare256.py
python -B report256.py REPORT_DIR
python -B test_compare256.py
```

The optional CUDA test `python -B verify_switch.py "$ARM"` exercises the old and new checkpoint formats on small disposable batches. Verification uses disposable parameters. World and policy training resume their own atomic checkpoints. Timing files separate batch preparation and training from the synchronous save. The report excludes each epoch's first update and uses RTX 4090 samples. The audit checks final weight hashes on the training host. Keep private data, per-start outcomes and weights outside public reports.

## Overlapping RGB loading and checkpoint writes

Use `python -B overlap256.py "$ARM" "$RANK"` for the world stage with the same working directory, environment, GPU allocation and rank as the original runner. The model, data schedule, optimizer, visual execution and validation are unchanged. A timing sidecar records the I/O runner hash. The synchronous runner can restore the resulting checkpoint and vice versa.

One CPU reader prepares the next batch of the current epoch using the original file checks and normalization. The main thread verifies the expected IDs, anchor and length. It serializes a complete checkpoint including all three RNG states into immutable bytes before starting the next batch. A single background writer uses fsync, atomic replacement and directory fsync for the PT and then JSON. The next optimizer step waits for that write and propagates errors. Validation and completion drain outstanding writes. On sudden interruption the last in-flight snapshot can be lost. The last atomically published PT is authoritative and restores the JSON.

Run `python -B test_overlap256.py STEP_18_WORLD_PT` with CUDA hidden to check full batch equality, snapshot isolation and failure propagation on a disposable CPU copy. Run `python -B measure_io.py GPU_CSV --count 3` from this experiment directory for the live comparison. The telemetry columns are timestamp, index, GPU utilization, memory used and power draw at one-second intervals in local time without headers or units. Use the original timing files with preserved modification times. GPU indices 0 and 2 run the overlapped path for seed 1000. Indices 1 and 3 run synchronous controls for seed 2000. Match step IDs, sample windows and anchors, exclude the first cold load and time through the final durable PT and JSON. This is a short throughput comparison across cards and seeds. Model quality needs separate validation.
