# PushT reward shaping and private trajectory replay

[Success replay, positive group credit and per-draw flow updates](flow_updates/README.md) · [Paired progress](flow_updates/PROGRESS.md)

[Dense training and evaluation](PROGRESS.md) · [Terminal-only reference](../GROUP_D.md) · [Offline measurements](AUDIT.md)

This is an opt-in reward for the Hybrid policy. The starting point is 40k SFT, with the
vision tower, connector and world model frozen. Success still requires the first actual
simulator step with coverage strictly above 95% within 300 steps. A clean evaluation uses
the original 50-action plan, eight-action execution and no added action jitter. Only
training credit changes. The archived D code, results and checkpoints stay intact.

## What changes a decision's reward

The following terms form a bounded potential Φ. We chose the weights in advance. Distances,
the angle scale and the point where the precision bonus reaches half its maximum come
from successful calibration rollouts. There is no reward for matching a particular action
or a specific route. The motion of the T matters even when the polygons do not intersect.

| Term | Maximum | Quantity used before multiplying by the weight |
| --- | ---: | --- |
| Approach | 0.03 | 2^(−gap/g₀) × (1−u₀)², with the phase rule below |
| Translation | 0.10 | q = 2^(−d/d₀) |
| Rotation | 0.07 | q × 2^(−a/a₀) |
| Current overlap | 0.14 | u = min(coverage / 0.95, 1) |
| Precision | 0.16 | u^p, where (c₈ / 0.95)^p = 0.5 |

- Gap is the surface distance from the radius-15 pusher to the two rectangles of the T.
  The initial overlap sets u₀. At the first object motion we lock this term to its value
  at the start of the current decision. Recontact cannot hide a bad push. Only past
  and current observations enter this calculation. Each reset clears the lock.
- d is the distance between the area centroids of the two T shapes. a is absolute wrapped
  angular error in radians. A half turn matters. The T has no half-turn symmetry.
- g₀, d₀ and a₀ are medians at reset, one vote per successful trajectory. c₈ is the median
  coverage eight simulator steps before success, bounded to [0.65, 0.90]. These constants
  stay fixed throughout RL. No evaluation start is used to fit them.
- Score the exact per-step overlap, never its running maximum. Each executed interval
  accumulates the signed changes. Include a short last interval and mask padding.

For discount 1, use **first hit + Φ(next) − Φ(current)**. Set Φ(next) to zero on both
success and timeout. The ledger retains the physical progress and a separate terminal
settlement of −Φ(final physical state). Each trajectory therefore returns exactly
**success − Φ(reset)**. A success beats every failure from the same start by one point.
A cycle in the same augmented state pays zero. Repeated contact, waiting and parking
near the threshold cannot increase total return. A partial or interrupted episode
must never be scored as a timeout.

Do not clip individual rewards, keep just positive increments, pay for time spent in a
region, bootstrap over timeouts or change the discount without rederiving the identity.
There is no new ordering of two failures from the same start. The signal is temporal.
Approximate GAE, the learned critic and the flow proxy can still take poor updates.
Evaluate the true success rate, retained SFT successes and conversion after reaching 90%.
Do not select policies by the sum of positive increments or by different-start shaped means.

## Integration

From the `rl` directory, add `dense` and the parent runtime modules to the module path.
Use `sft_traces.record_sft` with each verified seed-specific SFT actor and each of
`fit` and `audit`. These use two disjoint sets of 100 fresh scene seeds. The recorder
resumes by checking the saved parent, start order, archive CRCs and flow stream.

```bash
export PYTHONPATH="dense:.:..:../..:${PYTHONPATH:-}"
python -B -m unittest test_d test_rl test_dense
python -B dense/audit.py "$ARCHIVE"
python -B dense/check_traces.py "$ARCHIVE" --source raw
```

For a new run use a dedicated output directory and the original D or Drep sampling
streams. Call the adapter in place of the old collection and update pair.

```python
from audit import calibrate, verified_splits
from update import update

scale = calibrate(verified_splits(archive))  # once, before the first update
row = update(
    learner, pool, j, archive / "training", scale, tr, stop, digest, validate_rows, q.summarize
)
```

The caller supplies the existing D learner, pool, checkpoint helper and guard. Give the
run a distinct specification containing the reward code version, fixed scale and weights.
Use the original atomic checkpoint writer and the original clean evaluator. The sealed
D launcher still selects terminal-only training. Never point that launcher at a new run.
Use `check_traces.py --source training` to check the new archives with the same simulator.

For the paired study, `fit.spec_for` checks the reference specification and binds
the frozen calibration. `fit.run` uses the original D evaluation and restart code.
It compares draws with the same method, seed and round in the terminal-only run.
The first batch must also reproduce commands, decision inputs, outputs and outcomes.
Drep has its own action jitter stream. Each branch starts at the matching 40k SFT
checkpoint. We reload after round 1, checkpoint every 12 rounds, evaluate all 100 fixed
starts every 24 rounds and evaluate all 100 reserved starts at round 96. The simulator
success criterion stays unchanged. The chart separates exploration and evaluation.

```bash
python -B dense/progress.py "$FRESH" "$DENSE_RUN" "$REPORT_DIRECTORY"
```

Here `FRESH` holds the verified study2, rl1 and rl2 metadata. The new directory contains
D-1000, Drep-1000, D-2000 and Drep-2000. The report only needs the JSON receipts. The
training host separately verifies both archives for every round before marking completion.
Keep checkpoint files, per-episode data, machine configuration and logs private.

The adapter computes dense GAE and independently checks an equivalent implementation
using the unchanged binary D learner. Its residual value output V receives a detached
offset Φ during the update. With discount 1 and zero terminal potential the TD residual
for binary reward and V+Φ equals the one for dense reward and V. The regression target
shifts identically. This keeps the existing prediction diagnostic in success units.
The offset never enters the actor or backbone. The hook is removed even on exceptions.
GAE still uses λ = 0.95. Changes to credit or calibration have no effect on evaluation inputs.

## Retention and verification

Use a private directory outside version control. Each training batch has one immutable
raw archive and a matching credit archive. A batch contains all 32 episodes, including
timeouts, failures and early hits. The raw archive includes lossless RGB observations,
commands, physical states and velocities, per-step coverage, scene seeds, policy digest,
action statistics and both noise streams. Packed states include one reset per episode.
The credit archive binds the raw file by SHA-256 and stores all signed components, terminal
settlements, binary events, interval lengths, pre-update scores, advantages and targets.
The simulator replays commands and verifies pixels, pusher position, coverage and stopping
times before a batch can update the model. Each archive is read back before publishing
with a no-replace link. Conflicting retries abort. Recoverable collection failures leave
a separate rejected sensor stream when storage is available. Abrupt machine loss can
still lose an unfinished batch. No archive failure permits an optimizer step.

The optional historical replay uses `record_batch(..., reference=old_curve_row)` with
the exact **pre-update** actor. Only matching scene, noise, command, sample, decision
and reward digests qualify. Reconstructed runs stay under `recovered` and never train
the policy. For the four recorded rounds, run `audit.py "$ARCHIVE" --recovered` and
`check_traces.py "$ARCHIVE" --source recovered`. The latter replays the commands on CPU.
