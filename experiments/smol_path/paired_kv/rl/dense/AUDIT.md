# PushT offline reward audit

[Reward specification and replay commands](README.md) · [Original D results](../D_PROGRESS.md)

We scored **912 episodes and 235,238 executed commands**. The underlying policies were
frozen during collection and replay. No result below measures the success rate of a
policy trained on the new reward.

## Calibration

Each 40k Hybrid SFT checkpoint (1000 and 2000) ran 100 calibration scenes from
21,000,000 and 100 separate audit scenes from 21,100,000. Both policies used matching
initial observations and first flow draws per block. Neither set overlaps the two
official 100-start evaluations or the D training scenes. The policy sampled actions
without added jitter.

83 of 200 calibration episodes succeeded. The median initial surface gap was 118.59
simulator units, the median centroid distance was 114.51 and the median wrapped angle
error was 1.12474 radians. Eight actions before success, median coverage was 87.25%,
giving p = 8.14486. Median centroid error fell from 4.97 to 1.47 units and median angle
error from 1.89° to 0.88° over those last eight actions. In 41 of 83 successes, at
least one earlier nonterminal interval lost more than five coverage points. Temporary
retreat can be useful when the object must rotate.

The separate SFT audit informed a correction. The first rule kept paying for approach
after contact. Three intervals earned over 0.001 despite losing over 0.1 percentage
point of overlap and worsening both pose errors. Locking the approach term at the
first push removed all three. Feedback above the absolute 0.001 cutoff fell from
4,290 to 3,464 of 6,339 nonterminal intervals. Treat that split as development data.
The historical D and Drep checks below used the corrected rule.

## Replay results

Process feedback counts nonterminal decisions with absolute reward greater than 0.001.
Zero-overlap intervals had zero intersection throughout the executed prefix. A retreat
starts at or above 90% and drops more than 0.1 percentage point at the next decision.
The retreat column counts all strictly negative scores, including small ones.

| Source | Successes | Process feedback | Zero-overlap feedback | Penalized retreats |
| --- | ---: | ---: | ---: | ---: |
| Clean SFT calibration | 83/200 | 3,432/6,316 | 613/1,200 | 108/108 |
| Clean SFT audit | 91/200 | 3,464/6,339 | 622/1,220 | 101/101 |
| D with exploration | 105/256 | 4,373/8,028 | 689/1,416 | 151/151 |
| Drep with alternate jitter | 95/256 | 4,372/8,235 | 702/1,437 | 116/116 |

The original D archive contains per-round summaries and hashes. We independently
recreated the first rollout after each available pre-update policy at rounds 1, 25,
49 and 73, using 40k SFT and checkpoints 24, 48 and 72. Each of four fits contributed
32 episodes per sampled round. The 512 reconstructions matched the original action,
noise, decision, sample and reward digests. The other 92 rounds per fit are outside
this audit. Drep shares starts and flow draws with its paired D run. The two rows
are dependent, and the pooled counts describe replay coverage only.

On the same 16,775 exploratory decisions, terminal-only credit exceeded 0.001 in
absolute value **200 times (1.19%)**. The corrected rule crossed that threshold
**9,257 times (55.18%)**, including 512 terminal settlements. Among 16,263
nonterminal decisions, 8,745 (53.77%) crossed the threshold. At least 90% coverage
was already present at the start of 1,095 nonterminal intervals. Coverage was flat
to 1e-10 in 694 of them. Giving a recurring bonus for that plateau would reward
waiting. All 267 measured retreats received a penalty, 265 larger than 0.001.

Of the earlier exploratory retreats below 90%, 163 still earned over 0.001 when
position or orientation improved. None worsened both pose errors. These trade-offs
deserve monitoring in any future policy update.

## Checks and limits

- Simulator replay reproduced every RGB observation, pusher position, coverage,
  terminal outcome and stored physical state. A separate CPU pass recomputed the
  reward ledgers. The largest episode balance residual was 2.23e−16 or less.
- The largest sum of positive increments in a failed exploratory episode was 0.734.
  Including losses and settlement, every exploratory failure returned at most −0.051
  and every success at least 0.770. For identical starts the gap is exactly one.
- The arithmetic rules address cumulative reward exploits. They cannot guarantee
  that an approximate learner assigns credit correctly. A closed-loop comparison
  with matched starts, original success criteria and no added jitter remains necessary.
- Original and reconstructed trajectories, per-step ledgers, checkpoint contents
  and environment-specific configuration stay private.
