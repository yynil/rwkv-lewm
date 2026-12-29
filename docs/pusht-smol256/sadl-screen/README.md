# PushT · SADL weight screen

[Training status](../README.md) · [Protocol](../../../experiments/smol256/sadl_screen/README.md) · [Metrics](summary.json)

World models only. Seed 1000. The two running baseline seeds per architecture finish first. Further seeds and all control stages are on hold.

| Architecture | SADL | Committed steps | Validated epochs |
|---|---:|---:|---:|
| Full | 0.01 | 264/264 | 10/10 |
| Full | 0.03 | 12/264 | 0/10 |
| Full | 0.10 | 12/264 | 0/10 |
| Hybrid | 0.01 | 264/264 | 10/10 |
| Hybrid | 0.03 | 10/264 | 0/10 |
| Hybrid | 0.10 | 10/264 | 0/10 |

![World training and calibrated validation](curves.png)

Compare the same epochs across all six runs. H and Z are measured before and after projection. Covariance and singular-value ranks use entropy effective rank. Ratios below one beat persistence for observed inputs or the initial latent for free rollouts. Action gap is 100 × (shuffled MSE − correct MSE) / correct MSE. A positive value favors the correct actions. A single seed does not establish control success.

## Paired training through step 10

Means over the last ten shared steps or all available steps if fewer.

| Run | Loss | Step MSE | AR64 | Weighted SADL | Clip rate |
|---|---:|---:|---:|---:|---:|
| full_0.01 | 0.81424 | 0.22691 | 0.20415 | 0.00085 | 100.0% |
| full_0.03 | 0.80921 | 0.22363 | 0.20226 | 0.00069 | 100.0% |
| full_0.10 | 0.81795 | 0.22712 | 0.20031 | 0.00130 | 100.0% |
| hybrid_0.01 | 0.79805 | 0.22018 | 0.21066 | 0.00110 | 100.0% |
| hybrid_0.03 | 0.81682 | 0.22614 | 0.19941 | 0.00066 | 100.0% |
| hybrid_0.10 | 0.82593 | 0.22866 | 0.19714 | 0.00129 | 100.0% |

Waiting for the first shared validation epoch.
