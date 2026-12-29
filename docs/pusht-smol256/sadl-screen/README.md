# PushT · SADL weight screen

[Training status](../README.md) · [Protocol](../../../experiments/smol256/sadl_screen/README.md) · [Metrics](summary.json)

**Paused.** Both 0.01 baselines completed ten epochs for each of two seeds. The table compares seed 1000. No policy training is queued for these checkpoints.

| Architecture | SADL | Committed steps | Validated epochs |
|---|---:|---:|---:|
| Full | 0.01 | 264/264 | 10/10 |
| Full | 0.03 | 20/264 | 0/10 |
| Full | 0.10 | 21/264 | 0/10 |
| Hybrid | 0.01 | 264/264 | 10/10 |
| Hybrid | 0.03 | 17/264 | 0/10 |
| Hybrid | 0.10 | 17/264 | 0/10 |

![World training and calibrated validation](curves.png)

Compare the same epochs across all six runs. H and Z are measured before and after projection. Covariance and singular-value ranks use entropy effective rank. Ratios below one beat persistence for observed inputs or the initial latent for free rollouts. Action gap is 100 × (shuffled MSE − correct MSE) / correct MSE. A positive value favors the correct actions. A single seed does not establish control success.

## Paired training through step 17

Means over the last ten shared steps or all available steps if fewer.

| Run | Loss | Step MSE | AR64 | Weighted SADL | Clip rate |
|---|---:|---:|---:|---:|---:|
| full_0.01 | 0.71313 | 0.19947 | 0.26791 | 0.00119 | 100.0% |
| full_0.03 | 0.70751 | 0.19564 | 0.26950 | 0.00076 | 100.0% |
| full_0.10 | 0.70985 | 0.19932 | 0.27344 | 0.00073 | 100.0% |
| hybrid_0.01 | 0.68481 | 0.18878 | 0.28605 | 0.00174 | 100.0% |
| hybrid_0.03 | 0.71255 | 0.19716 | 0.26540 | 0.00060 | 100.0% |
| hybrid_0.10 | 0.71948 | 0.20092 | 0.26179 | 0.00052 | 100.0% |

The four new trials stopped before the first shared validation epoch. These partial training curves cannot establish which weight works best or predict control success.
