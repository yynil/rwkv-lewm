# PushT visual chunk benchmark

This isolated benchmark compares 64 and 128 frames per visual chunk in the 256 px world trainer with fixed position indices. Each pair uses an RTX 4090 with a 250 W power limit, full visual fine-tuning, 64 transitions per sequence, BF16 autocast and full BPTT. For each architecture we replay the same saved state twice per seed. Seed 1000 runs chunk 64 then 128. Seed 2000 reverses the order. We reverse both orders at batch 256.

The comparison uses the original 128 sequences from batch 19. Each timed update starts from step 18, including the optimizer, CPU and GPU random states and SIGReg stream. Both chunk sizes receive the same prepared batch. Preparation time is measured once per batch and charged to each trial. Times exclude checkpoint loading, CUDA warmup and disposal of the temporary output. Saving to the training volume is timed separately because concurrent writes may stall. GPU utilization is sampled during the training update only.

For each architecture, a clear improvement requires both seeds to improve and at least 5% mean throughput gain including RGB preparation, excluding saving. Otherwise, repeat with 256 sequences drawn from batches 19 and 20 without changing the 64-step horizon. Compare frames per second instead of updates per second across batch sizes. Enlarging the batch changes normalization and regularization statistics and the number of updates per epoch.

## Reproduction

Set up the [paired trainer](../README.md) and put its directory and dependencies on PYTHONPATH. Use one process per available card, with a single visible device. Use a fresh scratch directory separate from all runs. The script expects four numeric subdirectories with copies or hard links of the corresponding step-18 world-last.pt files.

| Directory | Architecture | Seed | Rank |
|---|---|---:|---:|
| 0 | full | 1000 | 0 |
| 1 | full | 2000 | 1 |
| 2 | hybrid | 1000 | 0 |
| 3 | hybrid | 2000 | 1 |

Launch the two ranks of each model together. The pair exchanges decisions using scratch gain files. A missing peer after 90 seconds triggers the larger batch trial. Keep benchmark outputs separate from resumable training. Each temporary checkpoint is discarded after saving.

```bash
python -B -u bench128.py "$ARM" "$RANK" "$SCRATCH/$INDEX"
```

For the optional GPU utilization report, keep summarize.py and report_bench.py in the scratch root alongside the four trial directories. Capture the following telemetry during the tests on the same host and timezone. The card indices must correspond to the table above.

```bash
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,power.draw,clocks.current.sm,memory.used,temperature.gpu,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown --format=csv,noheader,nounits -l 1 > "$SCRATCH/gpu.csv"
```

After the tests run `python -B "$SCRATCH/report_bench.py" "$REPORT_DIR"` to build the aggregate tables and graph. [Benchmark results](../../../docs/pusht-smol256/benchmark/README.md)
