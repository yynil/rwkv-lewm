# PushT credit assignment at 90% coverage

[Live dense FPO results](../PROGRESS.md) · [Trajectory audit](../near_goal/README.md) · [Paired training queue](../ablation/PROGRESS.md)

**The critic barely responds to the deadline.** With λ = 0.95, every one of the 9,444 near-goal decision advantages in rounds 25–56 had the sign of the eventual outcome. Local regressions could receive positive weights after a recovery. Conversely, an improvement followed by a timeout received a negative weight. This explains a limitation of the learning signal. Establishing a causal loss of closed-loop success requires the paired training runs.

![Critic calibration, credit timing, and the response of a real optimizer update](credit.png)

## Where the actual closed-loop gap occurs

The following evaluations use no extra action jitter. Each row compares two training seeds on 100 identical fixed starts per seed at round 48. A win is the first coverage strictly above 95% by physical step 300. A common start here means a start and seed on which both policies attained 90%. Intervals resample the 100 starts 20,000 times, keeping both seeds together.

| Fit | Comparator | Overall wins, out of 200 | Wins on common starts | Paired difference on common starts, pp [95%] |
| --- | --- | ---: | ---: | ---: |
| D | 40k SFT | 76 vs 90 | 58 vs 72 of 105 | −13.3 [−26.9, +0.9] |
| Drep | 40k SFT | 85 vs 90 | 70 vs 76 of 114 | −5.3 [−18.9, +8.3] |
| D | Terminal D | 76 vs 76 | 61 vs 59 of 104 | +1.9 [−12.9, +17.0] |
| Drep | Terminal Drep | 85 vs 83 | 74 vs 67 of 115 | +6.1 [−5.9, +18.0] |

D lost 33 SFT wins and gained 19 on the common starts. Outside them it lost and gained 18 each. Drep lost 33 and gained 27 on the common starts, then lost 14 and gained 15 outside them. The deficits versus SFT concentrate in finishing. Conditioning on the outcomes of both policies is descriptive and the intervals include zero. The overall primary comparison remains round 96 on reserved starts.

## Reconstructing credit

We checked the archived trajectory and credit digests, recomputed geometry, rewards, padding and terminal events, and reproduced λ = 0.95 advantages and dense value targets to absolute tolerance 1e−5 across 224 updates. These are 7,168 exploratory episodes and 236,903 valid decisions. Drep changes the jitter stream. D and Drep share starts within each seed, so their rows are dependent.

Let Φ be the pre-action potential, V the learned residual and P = V + Φ. For γ = 1 the two computations below give identical temporal differences. Terminal continuation is zero for both success and timeout.

```text
δ_t = (hit_t + Φ_next − Φ_t) + V_next − V_t
    = hit_t + P_next − P_t
A_t = δ_t + λ A_next
```

One decision normally covers eight actions. At λ = 0.95, 0.80 and 0.50, a later TD residual retains half its influence after approximately 108, 25 and 8 physical actions. For a fixed reset the shaped return is always success minus the starting potential. Finishing earlier has no extra payoff when success is otherwise guaranteed.

We fit diagnostic calibrators on rounds 1–24. The remainder, rounds 25–56, contains 4,096 episodes, 135,787 valid decisions and no training-scene overlap with the fit split. This is an out-of-time split from the **same evolving policies**, separate from the clean simulator evaluations. All 9,444 near-goal decisions start at coverage ≥90%, including 8,374 nonterminal ones.

* In eventual wins, 310 nonterminal decisions reduced coverage without improving either centroid distance or angular error. None received positive immediate reward. Nine had positive one-step TD, 309 had positive raw GAE, and all 310 had positive standardized GAE. Batch centering accounts for the last sign change.
* The mean immediate reward on those 310 was −0.0686, mean TD was −0.0655 and mean raw advantage was +0.2830. The mean contribution of the final TD residual alone was +0.3312. Subtracting just this term flips 266 raw signs. This subtraction measures the influence of the last residual.
* In failures, all 456 nonterminal decisions gaining over 0.1 percentage point of coverage received positive immediate reward. Of those, 319 had positive TD, yet none had positive standardized GAE.
* A still interval requires the T pose to remain within 1e−8 of its initial coordinates and unwrapped angle at every one of the next 24 physical steps. Overlapping windows count as separate decisions. A stationary T can coexist with necessary pusher repositioning.

## Does the critic understand time?

We took the same 994 reconstructed decision inputs from D-2000 round 49, including 109 near-goal states, and applied each round-48 value head twice. Only its clock input changed from 204 to 12 remaining steps. On near-goal states, average predicted success decreased by **0.063–0.077 percentage point** across the four heads. This measures the direct effect of the explicit clock input. The current head concatenates one normalized scalar to 1,346 other features. We have not isolated the effects of representation, learning rate or value targets.

| Near-goal slice | Decisions | Observed wins | Archived P | Time-calibrated P |
| --- | ---: | ---: | ---: | ---: |
| ≤24 actions left | 1,284 | 8.72% | 55.19% | 8.53% |
| >160 actions left | 1,305 | 61.30% | 55.51% | 54.74% |
| All | 9,444 | 34.88% | 55.33% | 35.19% |

The offline logistic fit uses only stale P, Φ and the pre-action budget, with a log clock and interactions. Outcomes supply labels only on the earlier fit split. Brier score measures squared error on the binary outcome, lower is better. Near-goal Brier was 0.2699 originally, 0.2272 after recalibration without the clock, 0.2259 using time alone, 0.1996 using just Φ and time, and 0.1995 using all three. Original versus full calibrated AUC was 0.533 vs 0.714. Most of the ranking gain comes from time.

The Brier change was −0.0705 [−0.0812, −0.0595] using 4,000 paired resamples of initial scenes. Each resample keeps the repeated rollouts and jitter variants of that scene together. Brier improved in each run. Counting only the first qualifying decision of each episode gave 0.2600 → 0.2289 over 1,821 episodes. In the >160-step slice the interval includes zero. A better forecast need not yield better control.

## Same-state action checks

For each qualifying decision we reset the simulator twice, replayed the exact prefix, checked all 14 state fields to 1e−9 and kept the original flow noise. We compared the archived noisy plan with that same plan without the additive action jitter, for at most eight steps or until success or timeout. The recorded branch reproduced all 9,444 outcomes and ending coverages.

| Result by the next decision | Count |
| --- | ---: |
| Both succeed | 522 |
| Only the exploratory action succeeds | 148 |
| Only the no-jitter action succeeds | 184 |
| Both miss | 8,590 |

Among the 184 missed immediate wins, 98 timed out and all had negative λ = 0.95 advantages. The other 86 recovered later and all had positive advantages. An advantage compares the action with a value baseline. The no-jitter alternative is a different reference. The 86 are instances of delayed success and cannot be counted as lost episodes. We did not simulate a new closed-loop continuation after a fork.

## Offline alternatives

All rows reuse exactly the same observed experience and per-update normalization. **Local** is a new exploratory schedule with λ = 0.50 at pre-decision coverage ≥90% and 0.95 elsewhere. It uses training reward geometry only and sends no new information to the actor or world model. It is not in the live queue.

| Critic / λ | Positive on worse poses in wins / 310 | Positive on still windows in wins / 573 | Positive on the 86 delayed wins | Sign agreement on 332 discordant forks | Final decision share of squared advantage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original / 0.95 | 310 | 573 | 86 | 74.1% | 8.7% |
| Original / 0.80 | 200 | 452 | 71 | 77.7% | 29.8% |
| Original / 0.50 | 51 | 276 | 48 | 82.8% | 63.5% |
| Original / Local | 182 | 205 | 67 | 76.2% | 11.8% |
| Calibrated / 0.95 | 302 | 562 | 85 | 74.1% | 7.9% |
| Calibrated / 0.80 | 193 | 368 | 71 | 78.6% | 26.2% |
| Calibrated / 0.50 | 52 | 171 | 44 | 86.7% | 56.8% |
| Calibrated / Local | 203 | 247 | 66 | 78.3% | 10.8% |

Success enters the TD target directly, so agreement on immediate hits is an easy diagnostic. Among the 1,288 pairs where neither branch won and ending coverage differed by more than one percentage point, the AUC for ranking which jittered action beat its no-jitter counterpart was 0.539, 0.566 and 0.633 with the original critic at λ = 0.95, 0.80 and 0.50. At λ = 0.50 calibration reduced this proxy AUC to 0.607. Coverage alone cannot determine eventual success.

Final decisions are just 3.02% of all decisions. At λ = 0.50 the final three decisions carry 86.4% of the squared standardized advantage. That statistic measures coefficient concentration before policy gradients, clipping and AdamW. Smaller λ reduces propagation of distant residuals but can leave little signal for earlier actions.

## Actual optimizer response

On a separate RTX 3090 Ti we restored each round-48 checkpoint three times, including the FP32 master weights, critic, both AdamW moments, step counters and RNG state. We replayed both optimizer passes of round 49, holding the archived RGB observations, executed commands, initial flow noise, sampled jitter and probe draws fixed across λ. The 4,175 decisions are the same across the three alternatives. The 4090 training workers continued unchanged.

| λ | Advantage cosine | First gradient cosine | Two-step AdamW cosine | Action shift cosine | RMS shift per coordinate | Held-out score correlation with advantage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.95 | 1.000 | 1.000 | 1.000 | 1.000 | 0.340 | 0.118 |
| 0.80 | 0.823 | 0.852 | 0.980 | 0.915 | 0.310 | 0.104 |
| 0.50 | 0.549 | 0.587 | 0.942 | 0.890 | 0.290 | 0.068 |

Cosines compare each variant with the λ = 0.95 replay. The gradient is measured before clipping on pass one. The parameter change is the FP32 difference after both optimizer steps. The action shift uses the same initial flow noise before and after updating and covers only valid action slots. Values are arithmetic means across four batches. An independent set of flow-matching probes measures score transfer. Positive advantage is a coefficient in a shared-parameter update and does not guarantee increased probability for that particular command.

The parameter changes are much more similar than the initial gradients. Shared optimizer history is a plausible contributor. We did not erase momentum to test that mechanism. All 12 first-pass gradient norms exceeded the clipping threshold of 1.0, while no second-pass flow ratio crossed the 20% clip boundary. The two kinds of clipping are separate. At λ = 0.95, all 66 nonterminal near-goal decisions in eventual wins received positive weights, but only 25 had higher scores on fresh flow probes. The surrogate score is not a measured action probability.

The replay is numerically close across GPU generations and does not claim bitwise identity. Across the four batches the largest absolute error in archived P was 0.000291, and in λ = 0.95 standardized advantage it was 0.001066. The reconstructed normalized action means had RMS errors of 0.00373–0.00537 and a maximum absolute coordinate error of 0.1669. The replays always score the original sampled actions. All policy differences are measured against the local pre-update model. One batch per fit cannot establish a learning curve.

**Next test.** Finish the separate fixed-λ and cadence comparisons first. A future critic-only ablation should explicitly model the remaining budget and validate calibration on unseen starts, keeping the actor, λ, execution period, task return and initial optimizer state fixed. Evaluate new and retained wins, conversion and extended stalls. Compare against terminal-only and 40k SFT. No schedule from this analysis has been deployed.

## Reproduction

The private archive includes camera data, controls, policy weights and optimizer states. It is excluded from Git. The scripts use a new private scratch directory, the existing dense reward and learner modules, and a read-only snapshot of the original runs. Use the same trainer environment and frozen model assets for the CUDA steps. For a synthetic smoke test without private data, run `python -B validate_credit.py --synthetic-only`. The staging helper verifies the two original archive digests against each committed row. Use the matching gym-pusht environment for simulator replay and NumPy, pandas, SciPy, PyArrow, PyTorch and Matplotlib for reporting.

```sh
# From this directory, with the dense, rl, paired_kv and original training modules on PYTHONPATH.
# WORK must not exist yet. FRESH contains the study2 and rl2 references.
python -B extract.py "$DENSE_SNAPSHOT" "$WORK"
python -B credit.py "$WORK"
python -B calibration.py "$WORK"
python -B branches.py "$WORK"
python -B fork_report.py "$WORK"
python -B validate_credit.py "$WORK"
python -B paired.py "$WORK" "$FRESH"
python -B clock_test.py "$WORK"
python -B replay_update.py "$WORK"
python -B update_report.py "$WORK"
python -B plot_credit.py "$WORK/report" "$WORK/credit.png"
```

[Credit estimator](time_credit.py) · [Validation](validate_credit.py) · [Clock sensitivity](clock_test.py) · [Simulator forks](branches.py) · [Optimizer replay](replay_update.py)
