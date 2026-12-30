# PushT · FPO with GAE and a success-only return

[Training curves and results](D_PROGRESS.md) · [Previous controls](README.md) · [Supervised policy](../STUDY40_PROGRESS.md)

Arm D tests whether a flow policy can preserve precise pushes when only reaching the goal pays a reward. Each fit starts from a 40,000-step Hybrid SFT checkpoint. It gets a fresh AdamW optimizer and a new critic. D uses no weights from either earlier RL policy.

## Pairing

| Fit | SFT seed | Training scenes and flow draws | Extra action noise |
| --- | ---: | --- | --- |
| D-1000 | 1000 | Same as PPO-1000 and FPO-1000 | Same |
| D-2000 | 2000 | Same as PPO-2000 and FPO-2000 | Same |
| Drep-1000 | 1000 | Same as D-1000 | Independent |
| Drep-2000 | 2000 | Same as D-2000 | Independent |

Each worker runs D. The two primary fits check round-one actions, actual execution lengths, outcomes and coverage against the previous controls before updating. The start and random draw hashes must match every round. The repeat runs change only the Gaussian action jitter stream. They measure sensitivity to exploration and are reported separately.

## Training signal

- The simulator pays **one point once** for the first coverage strictly greater than 95%. All other decisions pay zero. A 300-step timeout without success pays zero. There is no progress term, time cost or coverage input. The collector checks every trajectory against the simulator outcome.
- Every round runs eight fresh starts with four draws each. Training adds Gaussian noise with standard deviation 0.05 in normalized action coordinates. Each plan contains 50 commands and uses ten integration steps. At most eight commands are executed. Only the executed prefix contributes to the flow score.
- D retains the original FPO proxy, evaluated with four matched time and noise probes. It computes a separate advantage per decision using GAE with discount 1 and trace decay 0.95. The value target is the old value plus the unnormalized advantage. Future values are zero at termination and at the finite task horizon. The policy uses advantages normalized across active decisions.
- The actor learns at 5e-7 and the value head at 1e-4. Each round has two optimizer passes and ratio clipping at 0.2. Gradient norms are clipped separately at 1. The value head sees detached visual and Hybrid features, agent position and fraction of time remaining **before** the current decision. Only this head sees the clock. The vision encoder, connector and world model remain frozen. The simulator supplies all success labels. No critic is required to act.
- The critic has a linear scalar output. Brier score and calibration bins use predictions clipped to [0,1] **only for diagnostics**, recorded before updating on those episodes. Raw error and the fraction of out-of-range predictions are retained. GAE targets use the original values.

## Evaluation and interpretation

Each fit collects 3,072 training episodes across 96 rounds. At rounds 24, 48, 72 and 96, evaluation replays starts 1000–1099 with matched flow noise and no additional jitter. The last checkpoint also replays 73000–73099, previously used in SFT evaluation. This yields 2,000 new evaluation episodes across all four fits. The training process verifies the first checkpoint by reloading into a new optimizer, then saves every 12 rounds using the [existing atomic writer](rl_state.py).

The primary result is the final paired change in success versus the seed-matched SFT policy on the reserved starts. Secondary comparisons include mean peak coverage, the fraction of episodes reaching 90% that ultimately succeed, gains and losses of individual SFT successes, and paired changes versus the two prior RL policies. The 95% intervals resample matched starts with both seeds together. They quantify variation across starts for these fits.

D changes both the reward and advantage estimator compared with the earlier grouped FPO. Compared with the earlier PPO it changes the reward and policy score. Its critic also receives remaining time. These comparisons alone cannot attribute a gain to one component.

## Reuse the existing training entry point

Run from this directory using the same local runtime, assets, SFT study and completed PPO/FPO reference as the [original comparison](README.md). Keep all three output trees separate. Each worker has its own GPU. The reference is read-only.

```bash
python -B -m unittest test_rl test_d
torchrun --standalone --nproc-per-node=4 run_rl.py \
  --fresh "$FRESH" --assets "$ASSETS" --study "$STUDY40" \
  --group-d-reference "$RL" --output "$D_OUTPUT"
python -B report_d.py "$STUDY40" "$RL" "$D_OUTPUT" --output "$REPORT_D"
```
