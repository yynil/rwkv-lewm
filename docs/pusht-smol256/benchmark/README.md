# PushT 256 px · RTX 4090 visual chunk benchmark

[Training progress](../README.md) · [Protocol and code](../../../experiments/smol256/benchmark/README.md)

Each comparison starts from the corresponding seed’s step-18 checkpoint with identical optimizer and random states. The two seeds use opposite chunk orders. Visual positions are cached throughout. Each seed contributes one observation per setting after warmup. Results are specific to 64 transitions and a 250 W limit.

![Throughput and allocated memory](benchmark.png)

| Model | Batch | Chunk | Prepare s | Train s | Save s | Total s | Frames/s | Frames/s without save | Peak GiB | GPU busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 128 | 64 | 10.98 | 45.68 | 6.49 | 63.14 | 131.8 | 146.9 | 7.90 | 63.6% |
| Full | 128 | 128 | 10.98 | 45.76 | 6.87 | 63.61 | 130.8 | 146.6 | 13.82 | 63.6% |
| Full | 256 | 64 | 22.57 | 90.99 | 13.13 | 126.69 | 131.3 | 146.5 | 7.96 | 64.5% |
| Full | 256 | 128 | 22.57 | 92.37 | 11.29 | 126.23 | 131.8 | 144.8 | 13.87 | 65.0% |
| Hybrid | 128 | 64 | 9.75 | 54.21 | 9.92 | 73.88 | 112.6 | 130.1 | 7.90 | 54.7% |
| Hybrid | 128 | 128 | 9.75 | 54.36 | 10.01 | 74.12 | 112.2 | 129.8 | 13.81 | 54.9% |
| Hybrid | 256 | 64 | 19.18 | 108.31 | 12.55 | 140.04 | 118.8 | 130.5 | 7.96 | 55.2% |
| Hybrid | 256 | 128 | 19.18 | 110.04 | 13.32 | 142.53 | 116.7 | 128.8 | 13.87 | 55.4% |

Throughput counts 65 RGB frames per sequence, including the future target. Total time includes an atomic checkpoint on the training volume. Paired trials charge the same measured RGB preparation time to both chunks. GPU busy is the average utilization sampled once per second during updates. Peak is allocated PyTorch memory.

## Chunk 128 relative to chunk 64

The decision rule requires improved throughput for both seeds and at least 5% mean gain including RGB loading. Checkpoint time is reported separately because simultaneous writes can stall. The paired changes below use each seed’s own timings. Maximum absolute MSE differences are within-batch diagnostics.

| Model | Batch | Mean gain | Seed range | Clear gain | Max Δ MSE | Max Δ AR64 |
|---|---:|---:|---:|---|---:|---:|
| Full | 128 | -0.15% | -0.52% to +0.22% | No | 0.0000069 | 0.0037473 |
| Full | 256 | -1.20% | -1.51% to -0.89% | No | 0.0000058 | 0.0041144 |
| Hybrid | 128 | -0.22% | -1.34% to +0.90% | No | 0.0000102 | 0.0021408 |
| Hybrid | 256 | -1.34% | -1.76% to -0.92% | No | 0.0000122 | 0.0024477 |

Batch 256 joins two consecutive disjoint minibatches and changes the batch statistics and count of optimizer updates. Samples per second alone cannot establish equivalent training or simulator success. All benchmark updates were discarded.
