# PushT 纯视觉规则控制器

[English](README.md) · [LeRobot 评测与复现](LEROBOT.md) · [控制代码](expert.py) · [接触统计](contacts.json) · [LeRobot 汇总](lerobot_summary.json)

在 LeRobot 0.7.2 的 PushT 环境中，原始控制规则在 **10,000 个全新起点上全部成功**，平均 36.80 个动作。另有此前 Gym 评测用过的 1,200 个起点，LeRobot 复测同样全部成功。两批起点分开计数。

每步输入一张 96 × 96 RGB 图像，输出推杆在 512 × 512 桌面上的绝对 XY 坐标。控制器使用 OpenCV、NumPy 和自己的历史记录。没有视觉编码器、世界模型、策略权重、示范检索或在线物理搜索。LeRobot 使用 PyTorch 传递张量，策略参数为零。

![从起点出发及首次超过九成覆盖后所需的动作数](lerobot_curves.png)

## 快速运行

在 Linux x86-64 上准备 uv、curl、tar 和 Python 3.12。请在本目录运行。下面的命令创建独立目录，已有目录不会被覆盖。若本机已有含 dataset 和 evaluation 依赖的 LeRobot 0.7.2，可以先将环境中的 Python 绝对路径赋给环境变量 `LEROBOT_PYTHON`，脚本将复用它并单独安装仿真依赖。

```bash
bash setup_lerobot.sh .venv
bash .venv/run -m unittest -v test_expert test_table_frame test_lerobot
bash .venv/run run_lerobot.py --out outputs/check --panels dev
bash .venv/run run_lerobot.py --out outputs/matched --workers 6
bash .venv/run run_lerobot.py --out outputs/new --panels independent --workers 8
```

生成三个演示场景时，可使用以下命令。第一条调用 LeRobot 的视频导出，第二条额外标出接触点、决策状态和实际覆盖率。带标注版本还需要 Pillow、FFmpeg 的 libx264 编码器和 Noto Sans CJK 字体。每次运行使用新的输出路径。

```bash
bash .venv/run run_lerobot.py --panels demo --videos --out outputs/demo
bash .venv/run render_demo.py --lerobot outputs/lerobot-pusht.mp4
```

独立使用时只需 [expert.py](expert.py)、NumPy 和 OpenCV。每条新轨迹创建一个实例。输入通道顺序为 RGB，用 OpenCV 读取 BGR 图像时请先转成 RGB。

```python
from expert import Rules

controller = Rules()
command_xy = controller.act(rgb_uint8)
```

## 如何从轨迹得到规则

[离线统计程序](archive_review.py)读取 384 个训练批次中的 12,288 条探索轨迹，共 3,248,438 次实际动作，覆盖 1,536 个不同起点。成功 4,186 条，失败 8,102 条。仿真器真值只参与离线分析和评测核验。控制器运行时无需这些文件。

| 轨迹中的观察 | 控制规则 |
| --- | --- |
| 588,903 次符合筛选条件的接触中，力臂符号与转动方向一致的比例为 99.61% | 同时评估接触点对平移与转动的贡献 |
| 转角除以力臂与法向移动量乘积的中位数为 0.0003318 | 取倒数的近似值 3000，用 √3000 将转角误差换算到平移尺度 |
| 3,848 条达到 90% 后失败的轨迹中，3,215 条曾回落到 90% 以下 | 每个动作后重新定位和决策，接近目标时限制推进量 |
| 从 90% 以上进入成功状态的有效接触中，推杆移动距离中位数为 3.89 | 将靠近目标时的名义推进深度限制为 3.9 个桌面单位 |

[接触统计](contacts.json)包含 126 个达到最小样本量的区间。几何形状、颜色范围和部分动作阈值来自任务先验和开发集调试。以上统计存在同一轨迹内的相关性，单条启发式规则的独立贡献仍需消融验证。

## 每一步怎样控制

1. **识别。** 用颜色差分分离 T 形物体和推杆。根据三阶中心矩得到三个候选朝向，用 T 形的两个矩形轮廓消除方向歧义。
2. **选接触点。** 在 76 个候选位置上计算推入法向、力臂与预计纠偏方向，同时考虑推杆移动距离、边界和切换代价。
3. **绕行和推动。** 通过可见路径绕过 T 形物体。接触方向错误时先后退，必要时换边。接近目标时小步调整，并补偿上一条指令造成的运动滞后。
4. **脱困。** 连续 14 次观测没有明显进展时，短推或脱离后重新选择接触点。调试时可读取 `controller.trace`，字段见 [RULES.md](RULES.md)。

## LeRobot 测到了什么

使用 [PushtEnvConfig](https://github.com/huggingface/lerobot/blob/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/envs/configs.py) 和 [eval_policy](https://github.com/huggingface/lerobot/blob/9f4476652dc4371618fcbe1607620e2e3b9e46a2/src/lerobot/scripts/lerobot_eval.py)。每 0.1 秒决策一次，最多 300 个动作，首次覆盖率严格高于 95% 即成功。没有开启可选的桌边校准。

| 起点 | 成功 | 平均峰值覆盖 | 平均动作数 | 最长动作数 |
| --- | ---: | ---: | ---: | ---: |
| 固定 1000–1099 | 100/100 | 96.79% | 36.94 | 55 |
| 历史保留 73000–73099 | 100/100 | 96.76% | 36.54 | 62 |
| 先前 Gym 新增 970000–970999 | 1000/1000 | 96.72% | 37.25 | 70 |
| 全新 31000000–31009999 | 10000/10000 | 96.76% | 36.80 | 82 |

独立万次测试的 95% Wilson 区间为 99.962%–100%，只反映该起点分布的抽样不确定性。首次达到 90% 后，额外动作数中位数为 4，99 分位数为 14。1,961 场首次达到 90% 时已成功。两场一度跌回 90% 以下，随后均完成任务。只有 7 场留出了完整的 24 个后续动作供观察，这 7 场没有连续 24 步停滞。

[接口](lerobot_policy.py)在进入策略前丢弃坐标和文本，用精确的字节往返检查验证 RGB 转换。每个并行环境有独立历史。LeRobot 给出在线成功判定。每批结束后，[复核代码](run_lerobot.py)在独立的纯像素 Gym 实例重放，逐帧对比图像、指令、奖励及结束标志，计算真实覆盖率。所有 11,200 场共核对 412,591 个动作和 423,791 张图像。

## 限制与可迁移性

- LeRobot 的 PushT 仍使用 `gym-pusht 0.1.8`。结果证明这套接口能在同一任务上工作。没有测试 Meta-World、不同物体或真实机械臂。
- [绘图库对照](check_renderer.py)发现，LeRobot 默认的 pygame-ce 2.5.8 和旧环境的 pygame 2.6.1 生成不同画面。两者在同样 1,200 个起点上全部成功。将 LeRobot 的绘图库单独切换回 pygame 2.6.1 后，1,200 场完整动作序列与旧 Gym 记录逐字节相同。
- 规则依赖固定相机、桌面尺寸、颜色、T 形几何和目标位姿。先前 Gym 测试中，画面右移 1 像素时原版仅成功 13/100。[桌边校准](table_frame.py)在配对测试中恢复到 100/100，只验证过整数平移。可用 `--align-rails` 单独开启。
- 历史 Hybrid SFT 每次执行 8 个动作。规则每步都看图并了解任务几何，不能据此推断同样信息和控制频率下的模型能力。

## 文件索引

- 规则见 [expert.py](expert.py)、[table_frame.py](table_frame.py) 和 [RULES.md](RULES.md)。
- 原始轨迹分析见 [archive_review.py](archive_review.py) 和 [contacts.json](contacts.json)。
- Gym 对照见 [evaluate.py](evaluate.py)、[pure_pixels.py](pure_pixels.py)、[相机测试](verify_frame.py) 和 [汇总](summary.json)。
- LeRobot 入口见 [run_lerobot.py](run_lerobot.py)，检查结果与曲线数据见 [lerobot_summary.json](lerobot_summary.json)。
