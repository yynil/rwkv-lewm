# PushT with a camera and contact rules

[中文说明](README.zh-CN.md) · [LeRobot evaluation and setup](LEROBOT.md) · [LeRobot results](lerobot_summary.json)

**10,000 successes in 10,000 new starts** in the standard `gym_pusht/PushT-v0` simulation. [The policy](expert.py) takes one 96 × 96 RGB image per action. It uses OpenCV and NumPy on a CPU, with no learned parameters, environment calls, state input, reward feedback or seed lookup. It knows the table scale, target pose, object geometry, colors and command convention. It is specific to this task.

![Matched PushT tests and sensitivity to misalignment](overview.png)

[How the controller works](RULES.md) · [Aggregate results](summary.json) · [Contact statistics](contacts.json) · [Hybrid reference](../rl/dense/ablation/PROGRESS.md)

## What the training trajectories revealed

We examined the four original dense exploration runs, including successes and failures. The [offline analysis](archive_review.py) reads simulator poses, actions, outcomes and coverage **only for analysis**. It checked 384 training batches, each with 32 trajectories, across 1,536 distinct reset seeds. The data cover 3,248,438 actions. None of the evaluation episodes entered those measurements. The deployed controller reads no archives.

- Of 12,288 rollouts, 4,186 solved the task and 8,102 failed. Of the 3,848 failures that reached 90% coverage, 3,215 later slipped below it. The median final absolute angle error was 2.91° in these near misses and 0.95° in successes.
- Among 588,903 filtered contacts, the sign of the moment arm predicted turn direction 99.61% of the time. The median angular change divided by signed arm and normal translation was 0.0003318. This motivates balancing translation and rotation using a length of √3000 in simulator coordinates. The contact summary includes 126 sufficiently populated bins across face, absolute moment arm and stroke length. Counts group correlated steps within episodes.
- In moving contacts that started above or at 90% and crossed the success threshold, median pusher travel was 3.89 units. The controller limits nominal penetration to 3.9 units near the target. It scores 76 contact sites, moves around the T when necessary and resets its choice after 14 unproductive frames. Geometry, thresholds and motion control also include hand-designed heuristics tested on development starts. The correlations alone do not establish which individual rules caused the improvement.

## Matched comparisons

The original simulator ends on the first action with coverage **strictly above 95%** or times out at 300 actions. We verified that all installed Gym PushT Python sources matched their distribution checksums. [Reset checks](reset_keys.py) reproduced the RGB and pusher-position hashes in all 40 blocks of the earlier two-seed SFT reports. Only RGB enters the rule policy. The reserved split has appeared in earlier experiments.

| Same initial scenes | Rules success | Hybrid SFT 40k per seed | Difference in percentage points, paired 95% interval | Mean actions, rules / SFT |
| --- | ---: | ---: | ---: | ---: |
| Fixed 1000–1099 | 100/100 | 46/100, 44/100 | +55.0 [47.5, 62.5] | 37.17 / 254.23 |
| Reserved 73000–73099 | 100/100 | 45/100, 42/100 | +56.5 [49.5, 63.5] | 36.16 / 259.85 |

The [paired calculation](matched.py) resamples the 100 starts 20,000 times, keeping both training seeds together for each start. The intervals describe variation across starts only. Results compare complete systems. The rules get feedback after every action and use exact task priors. The 40k Hybrid predicts 50 actions and executes up to eight at a time. The gap cannot isolate the effect of architecture, training or decision period. SFT wins after reaching 90% were 90/139 and 87/138, compared with 100/100 on each panel for the rules. Step averages include all timeouts.

## Independent checks

The controller was frozen before the 100 fixed, 100 reserved and 1,000 fresh starts. It solved all 1,200. A separate [pixel-only evaluator](pure_pixels.py) uses `obs_type="pixels"`, so even the observation wrapper omits the measured pusher coordinates. The new 10,000 seeds span 26200000–26209999. The 95% Wilson interval on these starts is 99.962% to 100%, conditional on the same start distribution. We did not evaluate SFT on this panel.

Over 369,157 actions, the mean peak coverage was 96.77% per episode, with no observed fall back below 90% after reaching it. The median was 37 actions, the 99th percentile was 59 and the longest episode took 125. Six CPU processes completed the simulation in 160.6 seconds. Decision time averaged 0.360 ms inside `act` on a Ryzen 9 7900X. No GPU was required.

### A one-pixel failure mode

The first [stress test](stress_rgb.py) used 100 different starts. A 10% brightness reduction preserved 100/100 success. Moving the entire image one pixel right reduced success to 13/100. A pixel corresponds to 5.33 simulator units, enough to misalign the final contact. This motivated an optional [registration wrapper](table_frame.py) that finds the table rails by median intensity along the borders and shifts the incoming image back. It receives only RGB. The original policy remains byte-identical.

A [second paired test](verify_frame.py) used 100 further starts, 29000000–29000099. One offset per episode was applied to the observation only, preserving the physics and scoring. Each random coordinate was an integer in [−3, 3].

| Image | Raw ≥90% | Raw successes | Registered successes | Registered actions identical to the original unshifted rollout |
| --- | ---: | ---: | ---: | ---: |
| Unchanged | 100 | 100 | 100 | 100/100 |
| Right 1 px | 96 | 13 | 100 | 100/100 |
| Right 2 px | 9 | 0 | 100 | 99/100 |
| Random XY | 14 | 4 | 100 | 91/100 |

The correction assumes visible rails and integer translations. Subpixel motion, rotation, scale, clutter, different targets, different dynamics and real cameras remain unverified. The high success rate establishes a task-specific reference for the simulator.

## Run

Install the versions in [RULES.md](RULES.md), then run from this directory in Python 3.11 with assertions enabled. Choose fresh output paths.

```sh
python -B -m unittest -v test_expert test_table_frame
python -B evaluate.py --out panel-run --workers 8
python -B pure_pixels.py --workers 6 --output independent.json
python -B stress_rgb.py
python -B verify_frame.py
```

Use `from table_frame import TableRegistered` and create a fresh `TableRegistered()` at reset when the camera may be displaced. Call `policy.act(rgb)` on every observation. For the demo, install Pillow, FFmpeg with libx264 and Noto Sans CJK, then run `python -B render_demo.py demo.mp4`. The annotations are applied after acting. `python -B plot.py` regenerates the figure with Matplotlib.

Optional private archive checks use `python -B archive_review.py "$RL3_ROOT"` and `python -B matched.py extract panel-run | python -B matched.py compare "$RL4_ROOT/g95"`. Only aggregate statistics are included here. The rules and all simulation tests run independently of those archives.
