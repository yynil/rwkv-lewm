# Can a linear model read demonstrated PushT commands from the frozen world model?

[Closed-loop masks](PROGRESS.md) · [Readout code](../layer_kv.py) · [Reproduce the probe](probe_readouts.py)

A small offline diagnostic checks whether an intermediate layer adds command information to the last dynamics output. No policy was changed or run in the simulator for this probe.

**At a matched input width of 192**, adding the block 4 residual to the final dynamics output and reducing the pair with PCA changed command error by −0.041 units at ridge penalty 0.01. The paired interval includes zero. Replacing block 4 with the world encoder's current projected latent Z changed error by −0.715 units. The latter pair improved on the final output at each of the three penalties. Both pairs exclude the direct visual connector.

## Measurement

- Use the frozen Hybrid after mechanical-arm pretraining and PushT adaptation. Read the causal cache used in 40k SFT. The last saved tap occurs immediately before the last LayerNorm. Apply the frozen normalization to recover the final dynamics output. The [query](../observations.py) uses the current observation, carried state and a zero relative displacement. The query's returned state is discarded. The result is an action-conditioned readout under this fixed query. It is distinct from the persistent layer states and from the prediction projection.
- Z comes from the world encoder and projector before the temporal blocks. Block numbers refer to the residual after the feed-forward network. For comparison the earlier blocks use LayerNorm without learned affine parameters. The final output uses its learned LayerNorm. A separate row retains the last residual before normalization.
- Use all 206 demonstration episodes, with 24,208 positions that have a full eight-action target. Assign episodes to five folds once, keeping overlapping windows from a trajectory together. Regress the next eight XY targets including the current command, relative to current pusher position. Every probe also gets the two pusher coordinates. Width excludes these two inputs.
- Train a ridge readout on four folds and score the remaining fold, rotating over all five. Compute feature standardization and any PCA in the training folds only. Divide paired stream features by √2. For PCA, retain 192 components and rescale their aggregate mean squared value to one. The duplicate control checks whether copying a feature changes the prediction after scaling.
- Numbers are out-of-fold mean Euclidean XY errors in simulator units, averaged over all positions and eight commands. Lower is better. Columns show three penalties with the normal equations scaled by the training row count. Each comparison uses the same penalty for both inputs. Intervals resample whole episodes 10,000 times with the readouts fixed. They describe variation across episodes and exclude retraining uncertainty. The width controls are exploratory follow-ups.

## Results

| Inputs | Width | 0.001 | 0.01 | 0.1 | Difference from final at 0.01 [95%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Position only | 0 | 48.552 | 48.563 | 48.700 | +8.283 [+7.740, +8.838] |
| Current Z | 192 | 40.631 | 40.674 | 42.635 | +0.394 [+0.222, +0.568] |
| Block 4 before norm | 192 | 40.039 | 40.216 | 42.482 | -0.064 [-0.167, +0.038] |
| Block 8 before norm | 192 | 39.764 | 39.980 | 42.431 | -0.300 [-0.364, -0.236] |
| Block 1 normalized | 192 | 41.090 | 41.160 | 43.092 | +0.879 [+0.730, +1.029] |
| Block 2 normalized | 192 | 41.012 | 41.087 | 43.040 | +0.807 [+0.672, +0.943] |
| Block 3 normalized | 192 | 40.837 | 40.907 | 42.904 | +0.626 [+0.509, +0.746] |
| Block 4 normalized | 192 | 40.508 | 40.660 | 42.849 | +0.379 [+0.294, +0.466] |
| Block 5 normalized | 192 | 40.446 | 40.599 | 42.804 | +0.319 [+0.244, +0.394] |
| Block 6 normalized | 192 | 40.387 | 40.535 | 42.749 | +0.255 [+0.199, +0.313] |
| Block 7 normalized | 192 | 40.377 | 40.503 | 42.721 | +0.223 [+0.185, +0.259] |
| Final | 192 | 40.121 | 40.280 | 42.643 | +0.000 [+0.000, +0.000] |
| Final + block 4 | 384 | 38.565 | 39.917 | 42.638 | -0.363 [-0.418, -0.308] |
| Final + Z | 384 | 37.458 | 39.026 | 42.210 | -1.254 [-1.381, -1.126] |
| Final + block 8 before norm | 384 | 39.406 | 39.797 | 42.408 | -0.483 [-0.570, -0.397] |
| PCA final + block 4 | 192 | 40.016 | 40.239 | 42.675 | -0.041 [-0.090, +0.007] |
| PCA final + Z | 192 | 39.257 | 39.566 | 42.278 | -0.715 [-0.847, -0.584] |
| PCA final + block 8 before norm | 192 | 39.698 | 39.880 | 42.419 | -0.400 [-0.485, -0.315] |
| Duplicate final | 384 | 40.121 | 40.280 | 42.643 | +0.000 [-0.000, +0.000] |

## What this supports

The middle features contain information about the demonstrations. A small gain with twice the input width mostly disappears under this particular PCA control. PCA can discard low-variance information. Neither result establishes how a nonlinear action expert would use individual layers. All targets here come from demonstrations and all histories use executed demonstration controls. Errors do not measure recovery from policy mistakes, closed-loop success, or the quality of long-horizon predictions.

A useful next comparison would refit the same action expert with either the final dynamics output alone or the final output plus Z, keeping the direct visual shortcut off in both runs. Retain the original two-path fit as a reference and separately test the contribution of intermediate features with the same expert interface.

## Reproduction

Use Python 3.11 or newer with NumPy and CPU PyTorch. Supply the original frozen runtime, the verified causal tap cache and the PushT demonstration arrays. These private inputs are excluded from the repository. The script checks the source digests and prints the aggregate table.

```sh
python -B probe_readouts.py "$FRESH" "$TAPS" "$PUSHT_TRAIN_NPZ"
```
