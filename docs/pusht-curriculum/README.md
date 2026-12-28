# PushT · Full Attention, RWKV-v7 and Hybrid 3:1

[Training and evaluation protocol](../../experiments/curriculum/README.md) · single seed 3072

The simulator bank contains 1536 continuous training trajectories of 256 steps and 111 held-out trajectories of 512 steps. The splits use disjoint start families. The CPU checks passed for gradient continuity, rollout replay, complete data coverage, simulator resets and report generation. Each world transition represents five primitive actions.

**0 / 264 paired optimizer updates.** The remote 4090 queue can overlap the previous length study. It checks that all V2 SFT and PPO evaluations have released the device before GPU preflight. Training, 512-step extrapolation and closed-loop results are pending.

The trajectory controller uses physical feedback. Logged actions can convey information about state. Stage comparisons include additional optimization, and paired family intervals do not quantify training seed variability. These goal-image tasks differ from the fixed-target VLA benchmark.
