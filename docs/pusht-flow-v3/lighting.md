# PushT · visual robustness of the Hybrid policy

## Matched simulator rollouts

V3-A, training seed 1000, final SFT EMA, before PPO. Each condition uses the same 100 additional starts (540000–540099) and the same Flow draws. These starts are outside the V3 screening, monitoring and fixed test panels. All conditions use the existing JEPA encoder on CPU. The pose path supplies geometric inputs. The ViT path feeds visual and recurrent features. A dark path receives RGB multiplied by 0.6 before conversion back to uint8.

| Condition | Success /100 | Mean peak coverage | Gained vs clean | Lost vs clean | Paired p |
|---|---:|---:|---:|---:|---:|
| Clean | 11 | 0.696 | — | — | — |
| Both paths dark | 0 | 0.137 | 0 | 11 | 0.0009766 |
| Only pose dark | 0 | 0.126 | 0 | 11 | 0.0009766 |
| Only ViT dark | 0 | 0.311 | 0 | 11 | 0.0009766 |
| Both dark, then corrected | 19 | 0.723 | 15 | 7 | 0.1338 |
| Clean + privileged pose | 16 | 0.741 | 12 | 7 | 0.3593 |

The correction rescales each dark frame so its 95th percentile reaches 255, exploiting the white background. This is an exploratory intervention on uniform dimming. Local shadows were tested only on static images. The privileged condition replaces only the pose estimate with simulator labels and is diagnostic only. A policy trained on estimated poses can respond differently to exact poses. Neither intervention was used in the main training run. Paired p-values are exact two-sided McNemar tests, unadjusted for multiple comparisons. One policy seed cannot measure training variability.

## Frozen feature probes

Each cell gives median position error in units of the 512-wide workspace and median heading error in degrees. Lower is better. The first row uses V2 geometry directly. All other rows use separate linear ridge probes trained on clean reset images. No closed-loop score is attributed to DeiT.

| Readout | Clean | Dark | Partial shadow | Pixel noise | Dark corrected |
|---|---:|---:|---:|---:|---:|
| Fixed gray mask | 0.82 / 0.20° | 117.90 / 85.70° | 169.16 / 87.98° | 1.45 / 0.43° | 0.82 / 0.20° |
| JEPA CLS | 22.09 / 65.49° | 111.76 / 90.59° | 119.66 / 86.57° | 30.00 / 84.66° | 22.59 / 69.17° |
| JEPA projected Z | 19.57 / 77.86° | 193.55 / 84.06° | 145.60 / 86.85° | 23.63 / 82.62° | 19.94 / 77.48° |
| DeiT CLS | 42.00 / 31.48° | 189.18 / 33.75° | 110.90 / 53.47° | 164.30 / 74.26° | 43.83 / 30.74° |
| JEPA 4×4 patches | 20.79 / 78.79° | 107.44 / 89.56° | 744.80 / 86.06° | 23.59 / 82.61° | 20.55 / 77.46° |
| DeiT 4×4 patches | 7.32 / 18.94° | 31.41 / 25.33° | 59.68 / 78.29° | 68.89 / 86.50° | 7.54 / 18.62° |

The simulator supplies 1,280 additional independent reset seeds beginning at 550000. Fit on 768 clean examples, tune regularization on 256, then refit on all 1,024 clean examples and evaluate the same 256 held-out scenes under each transformation. No backbone or policy weights are updated. Shadows multiply part of each image by 0.5 with a soft vertical transition. Noise is independent Gaussian with standard deviation 25 on the 0–255 scale. Predictions are unconstrained, so errors can exceed the workspace width.

Both encoders receive the same full image resized to 224 with bilinear interpolation and ImageNet normalization. JEPA is the PushT-trained ViT-Tiny/14 (5,538,432 parameters, including the pooler). The [ImageNet DeiT-Tiny/16](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/tree/80e968688553f219e4a86f940ed945a23709c16f) has 5,524,416 encoder parameters. A 4×4 grid pools 16 local patch features of width 192 instead of using the single CLS vector. Readout dimension and patch size differ, so these comparisons do not identify a causal effect of pretraining alone.

[Reproduction code](../../experiments/pusht_rl_v3/lighting/README.md) · [Main V3 study](README.md)
