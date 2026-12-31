# PushT · Time calibration and local GAE

**Cancelled before training.** The [success replay and per-draw flow experiments](../flow_updates/README.md) take this slot. The original protocol remains below for reference.

[Live results](PROGRESS.md) · [Original dense FPO](../PROGRESS.md) · [Earlier controls](../ablation/README.md) · [Credit diagnosis](../credit_audit/README.md)

This is a 2 × 2 experiment on the Hybrid **RL fine-tuning stage**. The original SmolVLA action expert learns from demonstrations via flow matching. The independent value head here belongs to the subsequent FPO + GAE update. The policy never queries that head when selecting actions.

The new fits start after the execution-period and fixed-λ experiments finish, release all four GPUs and pass an independent archive readback. Each stage trains D and Drep with seeds 1000 and 2000 on four independent workers. Each worker starts from its own checked 40k SFT parent. No optimizer state crosses arms. A restart within an arm restores the critic, FP32 master weights, AdamW state, RNG and committed history.

| Cell | Critic prior | λ at pre-decision coverage below 90% | λ at or above 90% | Source |
| --- | --- | ---: | ---: | --- |
| Original | Φ | 0.95 | 0.95 | Archived dense D and Drep with fixed-eight replay |
| Time | Time-conditioned prior | 0.95 | 0.95 | New fit |
| Local GAE | Φ | 0.95 | 0.50 | New fit |
| Joint | Time-conditioned prior | 0.95 | 0.50 | New fit |

All four cells predict 50 actions, execute eight or stop at the end of the episode, and use a 300-action limit. No adaptive replanning is used here. Each new cell has four 96-update fits of 32 episodes, two FPO optimizer passes per batch, and the same dense reward, action jitter scale, learning rates, flow probes, precision, frozen vision, frozen world model and frozen connector. Drep redraws action jitter while preserving initial scenes and flow noise. Within each stream the first sampled actions and outcomes must match the original. Later on-policy trajectories can diverge, while exogenous random streams must match for every update.

## Time calibration

The previous audit found little direct sensitivity to the remaining budget. Its pooled eight-coefficient fit was exploratory. Refitting it across seeds gave opposite signs for the coefficient of the old value prediction. We therefore use the previously tested seven-term **progress and time prior** and keep a trainable additive residual with coefficient one in every arm. This tests the time-conditioned prior as a whole, including its fitted dependence on progress.

For each target seed, the calibration labels come only from the **other seed** in rounds 1–24 of the original dense D and Drep training streams. The two fits use 1,536 exploratory episodes each. No fixed or reserved evaluation label is used. The staged coefficients and their source digests are locked before training. Training seeds therefore have shared calibration history across the experiment and should not be counted as independent replications.

Let Φ be the original pre-action potential, u = 5(Φ − 0.25) and τ the remaining action budget divided by 300. Fit logistic regression on 1, u, u², log τ, τ, u log τ and u τ, using eventual success as a label and one observation per live decision. The residual head is unchanged. The time branch uses the fixed logistic prediction in place of Φ at the **value readout**. The original reward and both terminal settlements stay fixed.

```text
P_t        = V_residual(t) + prior_t
V_dense(t) = P_t − Φ_t
δ_t         = hit_t + P_next − P_t
            = (hit_t + Φ_next − Φ_t) + V_dense(next) − V_dense(t)
A_t         = δ_t + λ_t A_next
```

At success or timeout, P_next, Φ_next and A_next are zero. Each local λ uses only the currently observed pre-action coverage. It returns to 0.95 if the object slips below 90%. Coverage and elapsed time are available in the training archive. The policy receives no extra simulator signals. The GAE trace produces both policy weights and value targets, followed by the original full-batch normalization of policy weights. A separate float64 recurrence checks the archived dense and residual targets. The interaction can reflect changes in both the actor and the fitted value head.

## Registered comparisons

The primary endpoint is **D closed-loop success at update 96 on 100 reserved starts**, pooled over the two matched training seeds. Report Drep separately as a jitter sensitivity check. The reserved starts have been evaluated in earlier experiments and are outside the training stream. They are not a new blind benchmark.

* Use the original 100 fixed starts after updates 24, 48, 72 and 96. Use the 100 reserved starts at 96. Keep the original flow noise calendar, with no extra action jitter during evaluation.
* Report success above 95% coverage, peak coverage, successes divided by episodes reaching 90%, slips, and kept, lost and new wins relative to 40k SFT. The stall denominator includes episodes reaching 90% by action 276. A stall requires 24 consecutive actions at or above 90% with the T pose stationary within 1e−7 throughout all 25 states. Pusher repositioning can be useful.
* Compare each cell with the original, then the joint arm with each single intervention. The time main effect averages Time − Original and Joint − Local. The local main effect averages Local − Original and Joint − Time. The interaction is Joint − Time − Local + Original. For conditional differences, require eligibility in every arm of the contrast. Also show each arm's own denominators to expose selection effects.
* Pair by start and training seed. Use 20,000 bootstrap samples of the 100 start IDs, keeping the two seeds together. Intervals describe the evaluated starts for these fits. Report near-goal and final-24-action Brier separately on exploratory training rollouts. Lower Brier alone does not establish better control.

The three new cells contribute 1,152 updates, 36,864 exploration trajectories and 6,000 clean evaluations. The archived original and SFT are excluded from these counts.

## Acceptance and replication

One local RTX 3090 Ti test used a real 32-episode PushT batch with 8,846 executed actions. With both switches off, the updated policy and complete training-state fingerprints matched the original dense trainer exactly. All three interventions ran both optimizer passes, stored independent credit ledgers and restored atomic checkpoints. The maximum absolute discrepancy against the independent normalized-advantage recurrence was below 0.000001. Peak allocated memory for the three variants was 12,475–12,485 MiB. These tests establish functionality only and contribute no observations to the registered comparisons.

A second real joint batch contained 8,234 executed actions. Continuing directly and restoring the first checkpoint before applying this identical second batch produced matching training-state fingerprints and byte-identical credit ledgers. The largest absolute difference in the aggregate critic calibration bin sums was 0.00000763. The remaining update diagnostics matched. This tests restoration and the next update on one GPU, without asserting cross-device bitwise identity.

The CPU checks exercise mixed lengths, terminal masking, exact threshold equality, return to the higher λ after a slip, modified ledgers and hook cleanup on exceptions. The results publisher rejects mismatched start streams. The training host also checks pinned sources, prior completion receipts, disk identity and health, power caps, available space, the exclusive job lock and stop markers. Training artifacts stay on the external disk. Only source and aggregate reports are public.

[Training adapter](credit_update.py) · [Fold construction](fit_clock.py) · [Audit and pairing](factorial.py) · [CPU tests](test_factor.py) · [Reporting](report5.py)

Use the existing trainer environment and the modules in this directory, [the preceding ablation](../ablation), [the credit audit](../credit_audit), [dense reward](../) and [the RL trainer](../../). Before a new run, regenerate the private folds from the verified original dense archive with `python -B fit_clock.py "$DENSE_ROOT" > folds.json` in an isolated working copy. Run `python -B test_factor.py` with these module directories on PYTHONPATH. The host-side launcher and path configuration are private.
