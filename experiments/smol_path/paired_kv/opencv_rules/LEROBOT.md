# PushT RGB rules in LeRobot

[中文说明](README.zh-CN.md) · [Controller design](RULES.md) · [Results and histograms](lerobot_summary.json)

LeRobot's [PushT configuration](https://github.com/huggingface/lerobot/blob/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/envs/configs.py) uses the same `gym-pusht 0.1.8` physics as our earlier Gym test. This checks integration, rendering and closed-loop behavior on that table. A different robot, camera or geometry would require new tests.

[RulePolicy](lerobot_policy.py) is a parameter-free LeRobot policy. The input processor drops state, task and all other fields except the 96 × 96 camera. The adapter checks the float32 to uint8 round trip and keeps a separate [Rules](expert.py) instance per vector slot. At 10 Hz it issues absolute XY commands on a 512 × 512 table. The goal pose, scale, colors and geometry are known. Rail alignment was off.

[run_lerobot.py](run_lerobot.py) calls `make_env`, the environment processors, checkpoint interface validation and the upstream [eval_policy](https://github.com/huggingface/lerobot/blob/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/scripts/lerobot_eval.py) function directly. No model download or checkpoint CLI is required. The first coverage strictly above 95% wins. The limit is 300 actions.

| Start seeds | Successes | Mean peak coverage | Mean actions | Longest |
| --- | ---: | ---: | ---: | ---: |
| Fixed 1000–1099 | 100/100 | 96.79% | 36.94 | 55 |
| Previously reserved 73000–73099 | 100/100 | 96.76% | 36.54 | 62 |
| Prior Gym panel 970000–970999 | 1,000/1,000 | 96.72% | 37.25 | 70 |
| New 31000000–31009999 | 10,000/10,000 | 96.76% | 36.80 | 82 |

![Action count to success and after crossing 90%](lerobot_curves.png)

On the new panel, the 95% Wilson interval is 99.962–100%, conditional on this start distribution. The median was 37 actions and the 99th percentile was 60. After first reaching 90% the median was four more actions, with a 99th percentile of 14. In 1,961 cases that first crossing already solved the task. Two slipped below 90% and recovered. Only seven had 24 more observed actions, with no 24-step stalls in those seven.

LeRobot provides the success flags. For raw coverage each completed batch is replayed in a separate pixels-only Gym instance. The audit removes LeRobot's duplicated terminal command, retains the last observation and checks all frames, commands, rewards, terminations and success flags. In total 412,591 actions and 423,791 frames were checked. Timing includes simulator replay and process overhead.

## Reproduction

Run from this directory on x86-64 Linux with uv, curl, tar and Python 3.12. Use new output paths. The installer pins LeRobot 0.7.2 at `9f4476652dc4371618fcbe1607620e2e3b9e46a2`. To reuse an existing installation with the dataset and evaluation extras, export `LEROBOT_PYTHON` with its absolute Python path. The tested setup used that option with a separate [hashed wheel overlay](requirements-sim.txt). Set `SIM_WHEELS` to a local wheel directory for offline simulator installation.

```bash
bash setup_lerobot.sh .venv
bash .venv/run -m unittest -v test_expert test_table_frame test_lerobot
bash .venv/run run_lerobot.py --out outputs/check --panels dev
bash .venv/run run_lerobot.py --out outputs/matched --workers 6
bash .venv/run run_lerobot.py --out outputs/new --panels independent --workers 8
bash .venv/run run_lerobot.py --out outputs/demo --panels demo --videos
bash .venv/run render_demo.py --lerobot outputs/lerobot-pusht.mp4
```

The annotated video also needs Pillow, FFmpeg with libx264 and Noto Sans CJK. [plot_lerobot.py](plot_lerobot.py) reads the aggregate histograms. Keep per-start files, video exports and training archives outside version control.

## Renderer check

The 1,200 shared starts all agreed on success with the earlier Gym run. With pygame-ce 2.5.8, 236 had the same duration and none had an identical complete command sequence. Replacing only the LeRobot renderer with pygame 2.6.1 reproduced all 1,200 Gym command sequences byte for byte. Record the renderer version for paired work.

For this optional control, supply the earlier [Gym results](evaluate.py) via `--gym-results` during the matched run. Create a second, isolated simulator overlay with pygame 2.6.1 in place of pygame-ce. Keep all other versions fixed and verify only one pygame provider is visible. Run the following with that overlay's Python.

```bash
python check_renderer.py --workers 6 --gym outputs/gym --lerobot outputs/matched --out outputs/renderer-check.json
```
