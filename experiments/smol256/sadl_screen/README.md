# Seed 1000 · SADL screen

[Live curves and metrics](../../../docs/pusht-smol256/sadl-screen/README.md) · [Parent experiment](../README.md)

Finish the four in-flight world models at 0.01, including seeds 1000 and 2000 of both architectures. All four must have 264 committed steps, ten validation pairs and matching checkpoint receipts. Only the seed 1000 models serve as controls. Defer new seeds, SFT and PPO pending review.

| Slot | Predictor | SADL | Seed |
|---|---|---:|---:|
| 0 | Full attention | 0.03 | 1000 |
| 1 | Full attention | 0.10 | 1000 |
| 2 | 3:1 Hybrid | 0.03 | 1000 |
| 3 | 3:1 Hybrid | 0.10 | 1000 |

All four trials start from the same pretrained tower and the parent's initialization for the relevant architecture. New checkpoints live in separate weight and model directories. The trainer compares the initial parameter, optimizer and RNG fingerprint across new weights and compares first-step forward metrics to the same-architecture historical control. It checks the ordered samples, anchors and visual chunk on every update. It enforces the original configuration apart from the SADL coefficient and implementation fingerprints. The two weight-specific assertions in the parent are generalized in a separate update class without editing the pinned trainer. The weighted SADL loss enters the objective exactly once. At epoch starts and the chunk transition we measure the norm of its direct gradient on H before clipping.

The input is 256 pixels, with all visual layers trainable and a batch of 128 sequences. Keep the original 64, 128 and 256 transition curriculum, full BPTT, the 16 to 64 visual chunk change at step 10, cached position indices, SIGReg 0.015, INTACT, multiscale losses and the optimizer. Use the same asynchronous I/O format throughout the new trials. The parent adopted asynchronous I/O partway through training. The sweep compares representation quality, not I/O speed.

## Execution

Use the [parent environment](../README.md) and a single visible GPU per process. From the smol256 directory run the following commands. Launch one screen process for each slot 0 through 3 after the barrier passes. The wait command exits with code 10 while the baseline receipts are pending. The screen command also requires the pinned initialization, data and intact baseline checkpoint files. A restart resumes only a checkpoint from the exact same trial.

```bash
python -B sadl_screen/test_screen.py
python -B sadl_screen/audit_screen.py --wait --weights
python -B -u sadl_screen/screen.py "$SLOT"
python -B sadl_screen/audit_screen.py --weights
python -B report256.py REPORT_DIR
```

The CUDA test uses disposable four-sequence batches and checks parity with the original 0.01 update, isolated bridge gradients, initial RNG, replay and rejection of the wrong coefficient. It does not advance any training cursor.

## Reading the results

Use the same epoch for all three coefficients within each architecture. Evaluate all 111 held-out paths, each with 512 transitions. Report raw BN and BN recalibrated on training paths only. Read both effective ranks alongside centered energy and leading eigenvalue shares at H and Z. Check observed one-step MSE relative to persistence and free rollout MSE relative to the initial-state baseline at 64, 128, 256 and 512 steps. A shuffled minus correct action MSE above zero indicates that correct actions helped on these trajectories. Inspect the absolute errors and the normalized gaps together. Feedback actions may encode information about state. These comparisons do not establish closed-loop performance or generalization across seeds.
