# PushT after 90% coverage

[Training and evaluation](../PROGRESS.md) · [Reward definition](../README.md) · [Terminal reward baseline](../../D_PROGRESS.md)

**The pusher usually keeps moving without touching the T.** Replanning more often prevents many slips, but also interrupts approaches. In the matched SFT tests the lower slip rate did not produce a net increase in wins. The shaped reward gives zero immediate credit for waiting. Its ability to distinguish a helpful repositioning move from a detour is limited.

![Near-goal experiments on the same 179 SFT states and 87 mid-plan states](near_goal.png)

## What the plateau count measures

This audit fixes the [original progress snapshot](https://github.com/yynil/rwkv-lewm/blob/6c7258ad3376f4a98999753b2a5dce50024a11a5/experiments/smol_path/paired_kv/rl/dense/PROGRESS.md). It covers the first 13 rounds of D and Drep at seed 1000 and the first 14 at seed 2000. The 54 exploration batches contain 1,728 episodes. Of the 1,216 that reached 90%, 660 eventually exceeded 95%. The SFT comparison uses 400 clean 40k development episodes, with 274 reaching 90% and 174 succeeding. The two archives use different starts and exploration settings. These rates are descriptive.

An interval counts if its starting coverage is at least 90% and its eight steps end before the episode terminates. A flat interval has absolute endpoint change below 1e−10. Successful last pushes and timeouts are excluded by construction. One long failure can supply many intervals.

| Episodes | Flat / eligible intervals | No pusher–T contact among flat intervals | Median pusher path when flat |
| --- | ---: | ---: | ---: |
| Dense exploration, all | 2,047 / 3,347 | 2,028 / 2,047 | 74.4 |
| Dense exploration, eventual wins | 670 / 1,075 | 659 / 670 | 72.2 |
| Dense exploration, failures | 1,377 / 2,272 | 1,369 / 1,377 | 75.2 |
| 40k SFT, eventual wins | 190 / 321 | 189 / 190 | 71.9 |
| 40k SFT, all | 450 / 784 | 445 / 450 | 69.3 |

We replayed the saved actions in the simulator and counted only collisions between the pusher and the T. The object's position and angle stayed within 1e−7 of their initial values throughout every flat interval. The pusher travelled at least 14 simulation units per flat exploration interval. Of the 1,216 exploration episodes reaching 90%, 552 had any flat interval. The 247 episodes with at least three consecutive flat intervals accounted for 1,493 of the 2,047 flat intervals. Even 67 of the 174 successful SFT episodes contained a flat interval.

### Short pauses and prolonged loss of motion

Take one observation per episode at the first active decision boundary at or above 90%. Require at least 24 steps left on the clock, even if success later ends the episode early. Time to renewed motion measures the first change over 1e−7 in the T pose. This also captures motion due to inertia. The subset excludes immediate wins and mid-plan crossings that never reach a decision boundary above 90%.

| Time until movement | Dense exploration, eventual successes | SFT, eventual successes |
| --- | ---: | ---: |
| 1–8 steps | 227/453 (50.1%) | 73/125 (58.4%) |
| 9–24 steps | 87/172 (50.6%) | 21/34 (61.8%) |
| No motion in 24 steps | 44/130 (33.8%) | 6/16 (37.5%) |

In the 625 exploration episodes with motion within 24 steps, coverage improved by more than 0.1 point in the first four actions starting with that motion in 179/314 eventual wins and 71/311 failures. In successful SFT episodes the corresponding count was 51/94. The next push matters. This is an outcome-conditioned description, with the window clipped at first success. It cannot establish causality.

## Reward and policy update

The approach component locks at the first object motion. All 2,047 flat exploration intervals received zero immediate reward. All 882 retreats larger than 0.1 coverage point received negative reward. The return identity holds to 2.22e−16. These checks exclude a direct payout for parking in the observed data. They do not exclude inefficient behaviour.

With discount 1, a successful trajectory has return 1 − Φ(reset) regardless of the time spent repositioning. A chunk's policy weight also depends on later outcomes and the critic. The table counts positive **normalized GAE advantages**. We replayed the actual pre-update residual values, active masks, rewards and batch normalization of advantages across all 54 batches. The maximum absolute discrepancy at λ = 0.95 was below 1e−6. The other columns change only λ offline.

| Interval and final outcome | Count | λ = 0.95 trained | λ = 0.90 | λ = 0.80 | λ = 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gain, win | 120 | 120 | 115 | 98 | 85 |
| Flat, win | 670 | 668 | 639 | 538 | 381 |
| Retreat, win | 243 | 241 | 215 | 135 | 49 |
| Gain, loss | 185 | 0 | 0 | 1 | 37 |
| Flat, loss | 1,377 | 0 | 0 | 2 | 38 |
| Retreat, loss | 639 | 0 | 0 | 0 | 1 |

Gains and retreats exceed 0.1 point. This table omits 113 tiny nonzero changes. A positive advantage encourages the sampled chunk in the local objective. Some temporary retreats may enable a better push. Lower λ shifts more weight to the critic and can remove credit for useful preparations. These columns make no prediction about the success of retrained policies.

## Paired simulator interventions

We restored each prefix by executing the recorded commands from reset. Pixels matched exactly and the recorded simulator state matched within 1e−9. The Hybrid policy received its usual observations with all five recurrent phases reconstructed from history. The simulator's contact and overlap signals were used for cohort selection and scoring only. Six packed histories matched serial recurrence at the same batch shape in all phases. Changing the numerical batch shape to one produced differences up to 0.015625 in the recurrent tensors.

Every actor predicts 50 actions. Policies use the same initial state and common flow noise indexed by scene, episode slot and simulated time. We imposed the original 300-step timeout, stopped on first coverage strictly above 95% and added no action jitter in the comparisons below. The SFT archive supplied 179 active near-goal decisions from 129 distinct scene seeds. Selection did not depend on eventual success. This is a development sample, including scenes used to calibrate the potential. Each interval estimate below resamples scenes 20,000 times, keeping all occurrences of each scene together. It describes uncertainty across these scenes conditional on the fitted policies.

### Replanning every 8, 4 or 2 steps

All 179 SFT decisions shared the same first two actions. K = 8 and K = 4 also shared the first four. For the next 32 steps or until termination, moving from K = 8 to K = 4 reduced slips below 90% by 25.1 percentage points (95% interval −33.0 to −17.2), reduced contact by 21.8 points and increased complete immobility by 11.7 points. K = 4 gained 17 wins and lost 19, a net change of −1.1 points (−7.7 to +5.5). K = 2 changed success by −2.8 points (−10.0 to +4.4). Restricting to the 169 starts with all 32 steps on the clock gives 40, 40 and 37 successes. The chart above shows all starts.

A second test took episodes first reaching 90% in actions one through four of an eight-action plan. Of 104 still active at action four, 87 were still at or above 90%. Keeping the original four remaining actions led to 30 slips over those actions, versus 7 after replanning. The difference was −26.4 points (−37.7 to −15.9). Over the next 12 actions the counts of successes were 19 and 18 respectively.

A smaller check used the four dense actors after update 12 on 66 first eligible decisions from their own round-13 rollouts. They share only 15 scenes. K = 8, 4 and 2 gave 13, 14 and 12 successes with 31, 13 and 9 slips respectively. Seed-matched SFT from the same states gave 13, 15 and 12 successes.

### Matched policies trained with different rewards at round 24

We used the same 179 SFT states and their histories for each reward and matched the parent seed and run type. D and Drep give 358 tests per row on the same 129 scenes. The 32-step continuations exactly reproduce their first eight actions, coverage and termination masks from a separate short replay. The table counts each starting state once per run type over the available horizon.

| Reward | Execution period | Success | Slipped below 90% | Touched T | T never moved | Mean final coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Terminal | 8 | 87 | 159 | 320 | 21 | 89.1% |
| Dense | 8 | 84 | 147 | 306 | 32 | 88.8% |
| Terminal | 4 | 75 | 73 | 243 | 65 | 92.0% |
| Dense | 4 | 81 | 68 | 239 | 76 | 92.1% |

- With dense training, K = 4 saved 90 slips and introduced 11. It gained 27 wins and lost 30. The success difference was −0.84 points (−5.40 to +3.71). Immobility increased by 12.29 points (+7.67 to +17.14). A higher average final overlap coexisted with fewer wins.
- At K = 8, dense versus terminal changed success by −0.84 points (−5.08 to +3.43) and immobility by +3.07 points (+0.29 to +6.11). Of 11 extra static branches, 10 came from Drep. D alone went from 12 to 13. With K = 4 the success difference between rewards was +1.68 points (−1.66 to +4.95).
- At K = 8 the first eight actions already had 104 dense and 97 terminal cases with eight full static steps. Restricting the 32-step test to 338 branches per row with that much time left gives 30 vs 19 static cases and 80 vs 83 wins. These are exploratory contrasts, with no adjustment for multiple comparisons.

## Official full episodes

The [round 24 evaluation](https://github.com/yynil/rwkv-lewm/blob/3d571e5f35187e6d623958bd1006f702755e1e62/experiments/smol_path/paired_kv/rl/dense/PROGRESS.md) starts from reset. Each fit uses the same 100 fixed starts, K = 8 and no additional action noise. Drep changes the exploration jitter during training. It is a separate check. The two fits per row use different training seeds.

| Actor | Successes at seed 1000 | Successes at seed 2000 | Total wins / starts reaching 90% |
| --- | ---: | ---: | ---: |
| 40k SFT | 46 | 44 | 90/139 |
| Terminal D | 45 | 44 | 89/147 |
| Dense D | 38 | 50 | 88/153 |
| Terminal Drep | 40 | 46 | 86/150 |
| Dense Drep | 42 | 36 | 78/132 |

The number of starts reaching 90% depends on the policy. Compare unconditional success on all 100 shared starts per seed for the primary inference. The paired changes from terminal reward were −0.5 points (95% interval −9.0 to +8.0) for D and −4.0 (−13.0 to +5.5) for Drep. The primary reserved-start comparison is scheduled for round 96.

## Implications

Keep K = 8 for the ongoing experiment. A separate test could preserve the approach until contact and replan sooner when the last push risks overshooting. A deployable trigger would need to use policy observations. A simulator-only trigger should be labelled as an oracle. In a separate credit experiment, evaluate lower λ while keeping the execution period fixed. Track renewed motion within 24 steps, quality of the next push, slips and final wins. Penalizing every flat interval would also penalize many successful SFT approaches.

## Reproduction with private archives

The code reads the original study, dense training archives and private checkpoints. Only aggregate results and code are published. Use the paired study runtime (PyTorch 2.11.0+cu130, Transformers 5.22.2, gym-pusht 0.1.8) with the original model, simulator, RWKV kernel and frozen weights available. Place the paired study, RL and dense modules on `PYTHONPATH`. Analysis uses pandas and Matplotlib. The analysis scripts and the simulator scripts can run in separate environments.

Set `F` to the private study root containing `study2`, `rl2` and `reward_v1`. Set `W` to a private analysis folder with a read-only snapshot of the dense archive under `live` and checkpoint copies under `parents`. Run from this directory. Use a fresh work directory for different inputs because completed branches are reused. Native 40k files are named by training seed. Round 12 files use the run name. Round 24 files prefix it with `rl2-` or `rl3-`. The RL exports contain the original master weights, digest, step and spec. Preserve the original frozen backbone and frontend.

```bash
python -B near_goal.py "$F" "$W/live" "$W"
python -B contacts.py raw
python -B stalls.py
python -B credit.py
python -B warm.py first D-1000 Drep-1000 D-2000 Drep-2000 1000 2000
python -B warm.py mid 1000 2000
python -B branch.py first D-1000 Drep-1000 D-2000 Drep-2000 1000 2000 \
    D-1000+1000 Drep-1000+1000 D-2000+2000 Drep-2000+2000
python -B branch.py mid 1000 2000
python -B check_phase.py
python -B paired24.py rl{2,3}-{D,Drep}-{1000,2000}
python -B paired24.py --extend rl{2,3}-{D,Drep}-{1000,2000}
python -B contacts.py first mid r24 extended
python -B effects.py "$W"
python -B plot.py "$W" "$W/figures"
```
