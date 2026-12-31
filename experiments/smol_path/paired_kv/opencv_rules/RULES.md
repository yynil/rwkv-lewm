# PushT control from RGB and contact rules

A fresh `expert.Rules()` receives a 96 × 96 RGB frame after every action. It keeps previous commands and measured poses. All operations run on the CPU using OpenCV and NumPy. The controller requires no checkpoints, seed, simulator state, agent coordinates, coverage, or physics rollouts.

The rules assume the default colors, shape, radius-15 pusher, calibrated overhead image, fixed goal at (256, 256) with heading π/4, and response to absolute XY commands. These are strong priors. A policy acting in 8-step chunks has fewer opportunities to correct errors. The comparison describes performance on this particular simulator. See the [paired camera tests](README.md#a-one-pixel-failure-mode) for sensitivity to displacement. Different materials, objects and targets remain untested.

## Reproduce

Use a Python 3.11 environment. The runs below used Python 3.11.15. The evaluator uses the unmodified 300-step environment and stops at the first coverage strictly above 0.95.

```sh
python -m pip install gym-pusht==0.1.8 gymnasium==1.4.0 pymunk==6.11.1 pygame==2.6.1 shapely==2.2.0 opencv-python==4.14.0.94 numpy==2.4.6
python -B -m unittest -v test_expert
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B evaluate.py --workers 8 --out new-run
```

Each panel produces a JSON file with a summary, per-seed rows, action hashes, source hashes and dependency versions. Existing results are protected against overwrite. Use `--panels dev` for a quick check on 38000–38099. Development used separate starts including 38000–39999. The controller was frozen before running the three panels below.

| Panel | Starts | Success | Mean peak coverage | Mean steps | Max steps | Mean CPU decision time | 8-worker elapsed |
|---|---|---:|---:|---:|---:|---:|---:|
| Fixed | 1000–1099 | 100/100 | 96.87% | 37.17 | 68 | 0.360 ms | 1.58 s |
| Reserved | 73000–73099 | 100/100 | 96.646% | 36.16 | 61 | 0.346 ms | 1.46 s |
| Fresh | 970000–970999 | 1000/1000 | 96.726% | 37.27 | 66 | 0.344 ms | 12.65 s |

The fresh sample gives a 95% Wilson interval of 99.62%–100% under independent sampling from the same starting distribution. Reserved starts were used for previous policies. Mean decision time measures elapsed time inside `act`. Panel elapsed time includes simulation, rendering and worker startup.

All 1,200 episodes reached 90% and converted. In 240 cases the first crossing was already a success. The rest finished within 18 more actions. No episode dropped below 90% after reaching it. The 24-action stall test recorded zero events because every run finished before such an interval could be observed. The `opportunity` field only checks whether 24 actions remained in the nominal budget. The evaluator uses simulator coverage and block pose for scoring after actions. Only a copy of the RGB frame reaches the controller.

## How the rules work

1. **Find the T and pusher.** Split the masks by color difference. The third complex central moment of the T rotates by three times the heading. Compare the three possible headings against the known two rectangles. Shift the silhouette centroid toward the rotation center.
2. **Choose a contact.** Historical exploration contained 12,288 episodes and 3,248,438 actions. Among 588,903 filtered contacts, the signed moment arm predicted the turn direction in 99.61% of cases. The median heading change divided by signed arm and normal displacement was 0.0003318. Round its reciprocal to 3000 to balance rotation and translation. For each of 76 sites, project the pose error onto the push direction, then account for travel distance, reachability and the previous contact.
3. **Route and push.** Use a visibility graph with up to eight waypoints around the enlarged T. Execute one leg, measure again, and back away when switching sides. Reduce the nominal final stroke to at most 3.9 units near the goal, guided by the median final pusher travel in successful near-goal contacts. Compensate for lag using the previous command. Nudge the pusher out of a stalled configuration after 14 unproductive frames.

## Integration and telemetry

```python
from expert import Rules

policy = Rules()  # one instance per reset
action = policy.act(obs["pixels"])  # uint8 RGB in, float32 absolute XY out
```

A normal detection populates `policy.trace`. Complex values represent x + iy with image y increasing downward. `c`, `u`, `a` are estimated rotation center, orientation and pusher. `p`, `d`, `n`, `target` are body-frame pusher, goal offset, inward normal and next waypoint. The world waypoint is `c + u * target`. `theta` is the heading residual in radians, `e` the combined pose error, `k` the contact index, `q` its projected progress and `pos` the clipped command. `state` takes the values `route`, `push`, `back` or `release`.
