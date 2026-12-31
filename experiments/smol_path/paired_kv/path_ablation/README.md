# Does the action expert bypass the Hybrid world model?

[Paired results and curves](PROGRESS.md) · [Hybrid readout](../layer_kv.py) · [40k SFT](../STUDY40.md)

The policy combines a direct visual embedding with spatial features from the frozen Hybrid before each of 16 K/V projections. We test which inputs the **already fitted policy** uses and separately measure what the carried state contributes. All interventions run at inference. No gradient updates, reward functions, critics, PPO or checkpoint selection enter this experiment.

## Findings on the two fitted policies

Both single-input masks yielded 0 successes in 400 episodes each. With both inputs, success reached 162/400 (40.5%). Every first plan changed when either input was exchanged with another scene's real features. The observations support dependence on both sources in the fitted expert.

Keeping the current observation and clearing the carried state reduced success to 130/400 (32.5%). The full policy gained 8.0 percentage points over the reset policy, with a paired 95% interval of +2.0 to +14.0. The difference was larger on the original scenes (+12.5 points) than on the reserved scenes (+3.5 points, interval −5.0 to +12.0). Generalization to fresh fits and scenes needs further testing.

Among runs reaching 90% overlap, 162/274 (59.1%) finished with history and 130/255 (51.0%) finished after resets. These are descriptive rates for different sets of qualifying episodes.

## Five conditions

The [readout](path_masks.py) normally adds a scaled world feature to each input token. Each of the 64 visual slots gets a regional feature. The 48 language positions and one proprioceptive position get the spatial mean. Attention masks, token count, rotary positions, action expert, task text, measured pusher XY and flow integration are held fixed.

| Setting | Direct visual tokens | World features | Carried history |
| --- | --- | --- | --- |
| Both paths | Original | Current observation and past state | All five phases |
| Reset history | Original | Current observation | Empty at every decision |
| Mask world | Original | All 16 × 192 taps zeroed | Disabled |
| Mask direct vision | Zeroed | Current observation and past state | All five phases |
| Mask both | Zeroed | All taps zeroed | Disabled |

“Direct” refers to the vision tower and connector output that reaches the expert through the residual sum. The expert never consumes raw RGB pixels. When direct vision is disabled, the world still receives the true image. The image-dependent RMS multiplier is also replaced by a single scale of 135.8644867, measured on the first 256 training grids. This keeps the world contribution present on the visual slots and prevents a direct image-norm leak. Masking the world removes its contribution from **all 113 slots**, including language and proprioception. With both paths masked, the policy can still react to the measured pusher position.

A separate [history intervention](history.py) computes the normal current-frame query with empty state. This drops both RWKV memory and the local-attention history. It does not isolate the two types of memory. The complete first 50-action plan and the first executed interval must agree with the full policy before the two conditions can diverge.

## Pairing and checks

- Use the two Hybrid checkpoints after 40,000 SFT updates, training seeds 1000 and 2000. Keep the [same 100 original and 100 reserved simulator starts](../STUDY40.md). These starts have been evaluated previously. There are 200 unique starts and 400 start–fit pairs per condition.
- Run all conditions on one RTX 3090 Ti with PyTorch 2.11.0+cu130, Transformers 5.22.2, gym-pusht 0.1.8 and Gymnasium 1.4.0. Predict 50 actions with ten flow steps and consume eight per decision. Stop on overlap strictly above 95% or at 300 executed actions. The full policy advances the five causal observation phases using executed motion. Each block contains ten ordered environments.
- Keep the complete 38 × 10 × 50 × 32 flow noise bank paired by decision time, including unused draws after termination. Record start, noise stream, first plan, source and fitted-weight digests. The full-policy rerun on this card is the reference for all effects. The earlier training-machine scores use a different GPU.
- The [CUDA graphs](accelerate_eval.py) retain fixed tensor storage. Check against eager calls at capture and on fit changes. Cycling either input across ten scenes must change the plan when enabled and leave it exactly invariant when disabled. [Unmodified rollout checks](native_check.py) compare eager and captured full policies with both fits on the first ten reserved scenes. Actions, pixels and terminal outcomes must agree exactly. Only overlap calculations have a tolerance of 1e-12. All 5,701 executed commands and all pixels agreed for these 20 episodes. The largest overlap difference in the two-fit check was 3.33 × 10⁻¹⁶.
- Each archive holds valid frames, simulator state, actions and replan times. Replay checks pixels and reconstructs the geometry after acting. [Verification](verify_paths.py) recomputes outcomes from these records, checks SHA-256, validates every decision interval, and pairs complete blocks across both fits. The [content swap](swap_inputs.py) tests sensitivity to real, nonzero features from another scene at the first decision.
- Intervals use 20,000 paired bootstrap resamples of scene IDs, stratified by original and reserved starts. Both fixed fits travel with each resampled scene. The intervals exclude variation from fitting a new model.

## Interpretation

A mask changes the distribution of features presented to the frozen expert. Either loss of useful information or a response to unfamiliar activations can degrade control. The nonzero swap probes help check whether the content matters. They still combine potentially inconsistent observations and never measure closed-loop success. Assessing how well a visual-only or world-only policy could learn would require a separate paired training run.

The world readout carries current-image features as well as history. The difference between full and reset is the relevant test for the benefit of stored state. Neither masking experiment alone measures the quality of multi-step physics prediction.

## Run with the existing experiment assets

Inference uses the pinned offline 40k runtime, including its local model loader, archived simulator, CUDA extension, cached connectors and paired checkpoints. The public model loader has a different constructor. Put the private runtime first for inference. Keep assertions enabled, use a new output directory and provide both checked SFT checkpoints under the names below. The parent of the runtime contains the demo cache. Only aggregate results, tests and code are published.

```sh
# Run from the repository root inside the pinned environment.
export G="$PWD/experiments/smol_path/paired_kv"
export B="$G/path_ablation"
export F=/path/to/pinned/fresh
export W=/path/to/private/output
export PYTHONPATH="$F/align_smol1/gpu_deps:$B:$G/rl/dense/ablation:$G/rl/dense:$F/rl_v2:$F/kv_v1:$F/study_v2:$G/rl:$G/..:$PYTHONPATH"
# W contains sft-1000.pt and sft-2000.pt
# F contains study2/Hybrid-{1000,2000}/ with the original specs and 40k receipts
python -B "$B/run_paths.py"
python -B "$B/history.py"
python -B "$B/swap_inputs.py"
python -B "$B/native_check.py"
python -B "$B/verify_paths.py"
python -B "$B/test_paths.py"
# Optional comparison with the original 4090 SFT rollouts
export PUSHT_REFERENCE="$F/rl4/g95"
python -B "$B/report_paths.py" "$W/report" --reference
```

Omit `--reference` if the other device’s archived SFT evaluations are unavailable. The two rollout scripts can run independently. Both check for a STOP file at block boundaries in the runtime or output root. Delete neither the packed archives nor the receipts when resuming. Valid completed blocks are skipped and conflicting evidence stops the run. With the checkouts above and Matplotlib, the reporter also runs on CPU. Add `--partial` to summarize only the common prefix of completed batches while the rollout jobs are running.
