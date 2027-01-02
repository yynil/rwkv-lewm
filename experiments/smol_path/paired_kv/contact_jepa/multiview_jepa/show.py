"""Show synchronized reference and actual RGB inputs with learned T-block view weights."""

import argparse
import os
from pathlib import Path
import subprocess
import multiprocessing as mp
import numpy as np
from bank import sha, atomic_json
from jeplan import serve, load_net
from paired import eyes, observe


def play(pipe, model, seed, kind, drop):
    import gym_pusht  # noqa: F401
    import gymnasium as gym
    import torch
    from studio import render

    e = gym.make("gym_pusht/PushT-v0", obs_type="state")
    _, info = e.reset(seed=seed)
    settings = eyes(seed, 1, kind)
    pipe.send((None, 1))
    states, frames, covs = [], [], []
    done = cut = False
    for i in range(301):
        state = [*info["block_pose"], *info["pos_agent"]]
        pair = observe([state], settings, i, [0], kind, True, drop)
        states.append(state)
        frames.append(pair[0])
        covs.append(float(info["coverage"]) if i else None)
        if done or cut:
            break
        pipe.send(([0], pair))
        act, _ = pipe.recv()
        _, _, done, cut, info = e.step(act[0])
    assert done or cut
    e.close()
    x = torch.tensor(states, dtype=torch.float32, device="cuda")
    pair = torch.from_numpy(np.stack(frames)).cuda()
    with torch.inference_mode():
        weights = (
            torch.cat([model.views(v)[-1].softmax(1)[:, :, 0] for v in pair.split(96)])
            .cpu()
            .numpy()
        )
    ref = torch.tensor(
        [0, 0, 0, 12, 0, 0, 0, 0.95, 0.95, 0.95, 0, 0, 0.91], device="cuda"
    ).expand(len(x), 13)
    left = torch.cat(
        [render(y, ref[: len(y)], goal=True, side=384, aa=3) for y in x.split(32)]
    )
    both = (
        pair.transpose(1, 2)
        .reshape(-1, 96, 192, 3)
        .repeat_interleave(4, 1)
        .repeat_interleave(4, 2)
    )
    panels = torch.cat([left, both], dim=2).cpu().numpy()
    stats = dict(
        seed=seed,
        kind=kind,
        drop=drop,
        steps=len(covs) - 1,
        success=bool(done),
        peak=max(covs[1:]),
        end=covs[-1],
    )
    if drop:
        assert np.all(np.asarray(frames)[6:18, 0] == 132)
        stats["drop_mean_block_weight_b"] = float(weights[6:18, 1].mean())
    print(stats, flush=True)
    return panels, covs, weights, stats


def write(out, stream, font):
    from PIL import Image, ImageDraw, ImageFont

    faces = {n: ImageFont.truetype(font, n) for n in (17, 19, 21, 26)}
    ivory = "#f4f8fc"
    glass = "#b4ccdf"
    green = "#69e4c5"
    blue = "#92c0ff"
    orange = "#ffc778"
    for chapter, (frames, covs, weights, stats) in enumerate(stream, 1):
        for step, im in enumerate(frames):
            final = step == stats["steps"]
            missing = stats["drop"] and 6 <= step < 18
            canvas = Image.new("RGB", (1200, 576), "#0c1926")
            d = ImageDraw.Draw(canvas)

            def label(x, y, txt, size=19, color=ivory):
                d.text((x, y), txt, font=faces[size], fill=color, anchor="lt")

            tag = (
                "移动镜头与畸变"
                if stats["kind"] == "moving"
                else "复杂背景与镜头中断"
                if stats["drop"]
                else "极端斜视与畸变"
                if stats["kind"] == "unseen"
                else "复杂背景"
            )
            label(20, 16, f"PushT    /    {chapter:02d}    {tag}", 26)
            label(
                690, 21, "灰色 T 是物体，绿色 T 是目标。目标只在左图显示。", 19, glass
            )
            label(20, 66, "参考回放    ·    仅供观察", 19, glass)
            label(
                408,
                66,
                "镜头 A    ·    " + ("模拟断流" if missing else "模型输入"),
                19,
                orange if missing else green,
            )
            label(796, 66, "镜头 B    ·    模型输入", 19, blue)
            for j in range(3):
                canvas.paste(
                    Image.fromarray(im[:, j * 384 : (j + 1) * 384]), (20 + 388 * j, 99)
                )
            label(
                20,
                503,
                f"第 {step:03d} 步     覆盖率 {covs[step] * 100:.2f}%"
                if step
                else "初始画面",
                21,
            )
            label(20, 543, f"起点 {stats['seed']}    ·    Gym PushT", 17, glass)
            a = round(weights[step, 0] * 100)
            label(408, 503, f"T 块融合权重    A  {a}%    /    B  {100 - a}%", 19)
            d.rounded_rectangle((408, 543, 763, 553), 4, fill=blue)
            if a:
                d.rounded_rectangle(
                    (408, 543, 408 + round(355 * a * 0.01), 553), 4, fill=green
                )
            if final:
                label(
                    796,
                    503,
                    "任务成功" if stats["success"] else "300 步内未完成",
                    21,
                    green if stats["success"] else orange,
                )
            elif missing:
                label(796, 503, "人为遮住镜头 A，共 12 步", 19, orange)
            else:
                label(796, 503, "两路 RGB    ·    每路 96 × 96", 19)
            label(
                796,
                543,
                "结束帧只用于回放" if final else "目标只在规划阶段使用",
                17,
                glass,
            )
            out.write(canvas.tobytes() * (8 if step == 0 else 12 if final else 1))


def make(root, out, font, clips):
    os.environ["RGB_PLANNER"] = "late"
    path = root / "last.pt"
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=serve, args=(child, path, root))
    proc.start()
    child.close()
    try:
        assert parent.recv() == ("ready", sha(path))
        net = load_net(path)
        parts = []
        for clip in clips:
            seed, kind, drop = clip.split("/")
            parts.append(play(parent, net, int(seed), kind, bool(int(drop))))
    finally:
        if proc.is_alive():
            parent.send(None)
        parent.close()
        proc.join(15)
        if proc.is_alive():
            proc.terminate()
    assert proc.exitcode == 0
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1200x576",
        "-framerate",
        "8",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "fps=24,format=yuv420p",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "15",
        "-movflags",
        "+faststart",
        str(out),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as movie:
        write(movie.stdin, parts, font)
    assert movie.returncode == 0
    atomic_json(
        out.with_suffix(".json"),
        dict(model=sha(path), video=sha(out), parts=[p[-1] for p in parts]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "out"):
        p.add_argument(key, type=Path)
    p.add_argument(
        "--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    p.add_argument(
        "--clips",
        nargs="+",
        default=["46000002/moving/0", "50000000/mix/1", "46000272/moving/0"],
    )
    make(**vars(p.parse_args()))
