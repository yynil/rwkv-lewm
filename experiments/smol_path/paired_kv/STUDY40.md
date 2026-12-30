# PushT frozen vision and backbone · 20k to 40k

[Progress and simulator results](STUDY40_PROGRESS.md) · [20k protocol](STUDY20.md) · [20k results](STUDY20_PROGRESS.md)

Does continuing SFT improve control on unseen PushT starting states? The primary comparison is the change from 20k to 40k on 100 reserved starts, averaged over the two training seeds for each architecture. Intermediate scores on the original starts track learning. No model is selected using the reserved starts.

## Training

Each policy continues its own original fit. The SmolVLA and Hybrid runs for seed 1000 form one pair and the runs for 2000 form another. Each worker uses batch 32 with an independent optimizer. The frozen image encoder, connector, backbone and Hybrid readout stay fixed. Only the same 99,880,992 action expert and projection parameters receive gradients. PPO is paused.

- Each continuation checks the completed parent spec, model digest, sample order through 20k and training trace. It restores AdamW moments, step counters and CPU and CUDA random states, replays update 20,001 twice and compares the weights, optimizer, scores, random draws and random generator states. It then reloads the source for training.
- The original stream continues inside the 25th shuffled pass over 25,650 frames. Each policy gets 640,000 additional sample positions. Matching stream digests cover indices, validity masks, noise and flow times within each seed.
- Learning rate rises linearly from 2.5e-6 at the boundary to 2e-5 at update 20,500. The remaining 19,500 updates follow a cosine down to 2.5e-6. The [PushT study, section 4.3 and table 3](https://arxiv.org/pdf/2612.05650v1#page=7) reports 45% ± 6% for a frozen 40k run with a schedule spanning the full budget. Our continuation tests a second schedule after the completed 20k run. The 42% plot reference comes from the original 20k comparison.
- The parent files stay unchanged. The new directory receives a verified atomic checkpoint after each dataset pass and at each evaluation. All four new milestones are retained. The first new checkpoint occurs at 20,040 updates. A restart repeats any missing evaluation at a committed boundary before advancing.

## Simulator

| Set | Starts | Updates | Additional episodes |
| --- | --- | --- | ---: |
| Original | 1000–1099 | 25k, 30k, 35k, 40k | 1,600 |
| Reserved | 73000–73099 | 20k and 40k, after all four original-start evaluations at 40k | 800 |

Each decision uses ten flow integration steps to predict 50 actions and executes at most eight before replanning. Each episode lasts up to 300 actions. The Hybrid maintains the five causal observation phases used in training. Ten environments run together. Within each set all policies and checkpoints see the same ordered initial observations and seeded action noise. Early-finished blocks consume their unused noise draws. The checker compares the initial observations and first noise draw for every block.

Success requires peak overlap strictly above 95%. The secondary measure is mean peak overlap. The report keeps original and reserved starts separate and gives Wilson intervals per fit. Paired differences use 20,000 bootstrap resamples of the 100 shared starts, retaining both training seeds for each start. These intervals describe start variation for two fixed training seeds. Transfer to different tasks, cameras or dynamics is outside this test.

## Run with existing assets

Use the [paired runtime](README.md) and complete 20k checkpoint directories. The original and new output directories must be separate. The portable launcher writes per-policy receipts. The supervising service also writes one final receipt after all four succeed.

```sh
cd experiments/smol_path/paired_kv
torchrun --standalone --nproc-per-node=4 run_study20.py \
  --fresh /path/to/runtime --paired /path/to/previous-paired-run \
  --assets /path/to/smolvla-assets --continue-from /path/to/study20 \
  --output /path/to/study40
python report40.py /path/to/study20 /path/to/study40 --output /path/to/report
python -m unittest discover -s . -p 'test_*.py'
```

The [shared trainer](study20.py) delegates the extension to [study40.py](study40.py). The [validator](check40.py) checks parent history, continued training and both rollout sets before [reporting](report40.py). Only aggregate results are published.
