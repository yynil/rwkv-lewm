# Meta-World control with a frozen PushT Hybrid

[Experiment code and protocol](../../experiments/robot/README.md) · [Checkpoint metrics](metrics.csv) · [Aggregate results](summary.json)

With simulator coordinates, all four task-specific heads reached 20/20 closed-loop successes after 48 epochs. The same heads also reached 20/20 with memory reset each step. This test leaves little room to detect a memory benefit. It uses one seed, 64 demonstrations per task and 20 held-out starts per task. The expert and learned policies use the same success criterion.

![Training action error and closed-loop success counts by checkpoint](curves.png)

## Replacing object coordinates with a camera estimate

On the same 20 push starts, using the frozen PushT ViT and a trained position readout reduced successes from 20 to 5. The controller still received proprioception, a prescribed goal and a fixed object height estimated on training data. Mean planar position error was 42.7 mm at reset and 81.6 mm over the rollout, averaging the per-episode means. Estimation errors and changes to the visited states can compound under closed-loop control.

This is an adaptation experiment. It does not establish a benefit from pretraining or demonstrate zero-shot manipulation. The ALOHA and LIBERO environments and the RoboCerebra mapping passed short simulator checks only.
