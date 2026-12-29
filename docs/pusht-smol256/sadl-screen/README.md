# PushT · SADL weight screen

[Training status](../README.md) · [Protocol](../../../experiments/smol256/sadl_screen/README.md) · [Metrics](summary.json)

World models only. Seed 1000. The two running baseline seeds per architecture finish first. Further seeds and all control stages are on hold.

| Architecture | SADL | Committed steps | Validated epochs |
|---|---:|---:|---:|
| Full | 0.01 | 264/264 | 10/10 |
| Full | 0.03 | 1/264 | 0/10 |
| Full | 0.10 | 1/264 | 0/10 |
| Hybrid | 0.01 | 264/264 | 10/10 |
| Hybrid | 0.03 | 1/264 | 0/10 |
| Hybrid | 0.10 | 1/264 | 0/10 |

![World training and calibrated validation](curves.png)

Compare the same epochs across all six runs. H and Z are measured before and after projection. Covariance and singular-value ranks use entropy effective rank. Ratios below one beat persistence for observed inputs or the initial latent for free rollouts. Action gap is 100 × (shuffled MSE − correct MSE) / correct MSE. A positive value favors the correct actions. A single seed does not establish control success.

## Paired training through step 1

Means over the last ten shared steps or all available steps if fewer.

| Run | Loss | Step MSE | AR64 | Weighted SADL | Clip rate |
|---|---:|---:|---:|---:|---:|
| full_0.01 | 0.95227 | 0.28040 | 0.18956 | 0.00119 | 100.0% |
| full_0.03 | 0.95466 | 0.28040 | 0.18956 | 0.00358 | 100.0% |
| full_0.10 | 0.96302 | 0.28040 | 0.18956 | 0.01194 | 100.0% |
| hybrid_0.01 | 0.95227 | 0.28040 | 0.18956 | 0.00119 | 100.0% |
| hybrid_0.03 | 0.95466 | 0.28040 | 0.18956 | 0.00358 | 100.0% |
| hybrid_0.10 | 0.96302 | 0.28040 | 0.18956 | 0.01194 | 100.0% |

Waiting for the first shared validation epoch.
