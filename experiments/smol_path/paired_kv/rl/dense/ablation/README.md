# PushT execution period and GAE ablations

[Live results](PROGRESS.md) · [Current reference](../PROGRESS.md) · [Motivation and trajectory audit](../near_goal/README.md)

The primary endpoint is clean closed-loop success within 300 simulator actions on the 100 reserved starts at update 96. The comparison uses the two training seeds together for D and separately for Drep. The same reserved starts appeared in earlier reference evaluations. They measure performance outside the training and fixed-start streams. They are not a new blind benchmark.

## Two separate questions

| Question | Reference | Intervention | Held fixed |
| --- | --- | --- | --- |
| Can earlier corrections improve finishing? | Execute eight of 50 actions | Check for replanning at elapsed actions two and four, always refresh by eight | Identical frozen SFT or λ = 0.95 checkpoint, input history before branching, simulator start and calendar of noise draws |
| Does shorter credit assignment help? | λ = 0.95 | Independently train λ = 0.80 and λ = 0.50 | Eight actions per plan in training and testing, 40k SFT parent, dense reward, exploration streams, FPO, critic and optimizer settings |

The adaptive arm tests deployment of the **same policy**. Only the λ arms train additional policies. There is no combined intervention. Drep keeps the same starts and flow noise but uses an independent action-jitter stream during training.

### Execution rule

At every eligible check the controller uses only the current 96 × 96 RGB frame and the observed pusher position. It estimates proximity from the nearest T-coloured pixel and counts visible green goal pixels. With an estimated centre-to-pixel distance at most 19.5 simulation units, it can refresh after two actions if at most 16 goal pixels are visible, or after four if at most 46 remain. Otherwise the policy keeps its original plan until eight actions. The gate requires a plausible object mask and defaults to eight when the mask is missing. Cutoffs were set using development imagery before the fixed and reserved tests. They are specific to this renderer. An increase in inference calls is a cost of earlier replanning.

The 50-action predictor and five causal world-model phases process the same history as the existing Hybrid policy. Each environment has its own plan and clock. The evaluator draws all 38 standard noise tensors in the original order, including unused slots. Extra draws use a separate generator keyed by simulation time and start block. A decision by one environment cannot move another's noise stream. No action jitter is added. Scoring uses the simulator only after action selection. The old fixed evaluator's start, first noise, first plan, wins, terminal steps and peak coverage are checked before accepting a comparison.

### Credit assignment

The existing [dense reward trainer](../fit.py) and [GAE implementation](../../rl_policy.py) are reused. The per-process λ applies to both the learner and the independent dense-credit check. Both new settings start from their seed-matched 40k SFT model. Each uses 96 updates of 32 complete trajectories and two optimizer passes, with the same 250 W device limit. The camera encoder, connector and world model remain frozen. The original four λ = 0.95 runs supply the control.

Every update matches scene and exploration draws to the archived reference. The first update must also reproduce the actual commands and outcomes. Later actions may diverge as learning proceeds. All exploratory trajectories and their signed credit ledgers are kept privately. The trainer atomically replaces its verified resume checkpoint after update one and every 12 updates. It reconstructs the optimizer from disk after the first update. Milestones 24, 48, 72 and 96 are retained. Final audits recompute normalized advantages and value targets from the saved pre-update predictions.

## Endpoints and counting

- **Success** means the first real coverage strictly above 95%. Mean peak coverage is secondary.
- **Conversion** divides wins by episodes reaching at least 90% on any physical action. The paired report also compares the intersection of starts reaching 90% in both arms.
- **Prolonged stall** counts an episode once if there is any window of 24 consecutive actions at or above 90% whose T position and angle each stay within 1e−7 of the window's initial pose. The denominator includes all episodes first reaching 90% with at least 24 actions left on the clock, including quick subsequent wins. Every physical frame is inspected. This definition does not depend on the plan length.
- **Slip** counts a fall below 90% after reaching it. The report also records decisions per episode and the distribution of completed execution intervals.
- **Paired uncertainty** uses 20,000 resamples of the same 100 scene indices, keeping both training seeds for each index together. Report new and lost wins separately. Treat multiple contrasts as exploratory. Two fitted seeds do not estimate variability over all training runs.

## Schedule and evidence

| Stage | New training episodes | Clean test episodes |
| --- | ---: | ---: |
| SFT and λ = 0.95 fixed versus adaptive | 0 | 4,800 |
| Fixed λ = 0.80, four fits | 12,288 | 2,000 |
| Fixed λ = 0.50, four fits | 12,288 | 2,000 |
| Total | 24,576 | 8,800 |

Each RL fit uses 100 fixed starts at updates 24, 48, 72 and 96, plus 100 reserved starts at 96. SFT is measured once per seed, split and execution rule. The fixed λ = 0.95 controls are re-evaluated to recover physical motion histories. Archived summary counts alone cannot measure long stalls. Each completed block of ten episodes has a replay archive and an atomic receipt. No partial block enters an aggregate.

## Validation and reuse

Run `python -B test_design.py` for CPU tests covering gate behaviour, physical-time accounting, success boundaries, missing completion records, draw mismatches and the GAE recurrence. The GPU runner uses the existing private runtime, frozen assets, training archives and launch guards. `trial.py` is the per-rank entry point. In the private layout the experiment code sits next to the previous runtime and dense trainer. `report.py` needs the JSON receipts, the output directory and the verified code manifest digest. Only aggregate tables, charts and experiment code are published.

A local 3090 Ti integration test using 10 separate development starts matched the original 2,639 executed actions and RGB frames with K = 8. The adaptive gate exercised all three periods. A separate 32-episode batch was shared across all three λ values for one real update each and an optimizer reload. These checks do not estimate effectiveness. Device-specific random streams differed from the 4090 reference. The official training pairs must match on their original hardware.
