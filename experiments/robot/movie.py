"""Side-by-side, time-synchronized closed-loop rollouts from the renderer."""

import json
import subprocess
import sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from world import ROOT, TASKS, TEST

OUT = ROOT / "outputs"
NAMES = ["到达目标", "推动圆柱", "抓取与放置", "使用工具推动物体"]
LATIN = "/usr/share/fonts/truetype/lato/Lato-"
CN = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"


@lru_cache(None)
def font(size, kind):
    return ImageFont.truetype(CN if kind == "cn" else LATIN + kind + ".ttf", size)


bg = "#0C141E"
white = "#F5F7FA"
muted = "#ACBDCB"
green = "#50E5BA"
blue = "#74B9FF"
peach = "#FFB680"


def label(d, pos, txt, size, fill=white, kind="Bold", anchor="lm"):
    if any(0x3400 <= ord(c) <= 0x9FFF for c in txt):
        kind = "cn"
    d.text(pos, txt, font=font(size, kind), fill=fill, anchor=anchor)


def frames(task, cam=False):
    idx = TASKS.index(task)
    keys = ["0", "48", "expert"] if not cam else ["0", "vision", "48"]
    batch = []
    for key in keys:
        f = ROOT / "frames" / f"{task}-{TEST[0]}-{key}.npz"
        with np.load(f) as v:
            batch.append((v["rgb"], v["rewards"], bool(v["success"])))
            if key != "vision":
                stat = json.loads((ROOT / "results" / f"{task}-test.json").read_text())["runs"][
                    key
                ][0]
                assert stat["seed"] == TEST[0] and stat["success"] == bool(v["success"])
    palette = [peach, green, blue]
    subtitle = (
        ["EPOCH 00", "EPOCH 48", "REFERENCE"]
        if not cam
        else ["EPOCH 00", "RGB + PROPRIO", "STATE + GOAL"]
    )
    names = (
        ["未训练动作头", "训练后动作头", "脚本专家"]
        if not cam
        else ["未训练动作头", "视觉估计物体位置", "模拟器提供物体位置"]
    )
    n = max(len(data[1]) for data in batch)
    base = Image.new("RGB", (1600, 900), bg)
    d = ImageDraw.Draw(base)
    label(d, (52, 43), "RWKV-LeWM    /    META-WORLD     +     LeRobot", 22, green, "Heavy")
    label(d, (52, 101), NAMES[idx], 40)
    label(
        d,
        (1548, 43),
        "PUSH-T HYBRID     /     3 : 1      •      SEED 27000",
        20,
        muted,
        "Bold",
        "rm",
    )
    label(d, (1548, 103), task, 32, white, "Heavy", "rm")
    d.line((52, 144, 1548, 144), fill="#273847", width=2)
    for j, (rgb, rewards, ok) in enumerate(batch):
        x = 52 + j * 508
        d.rounded_rectangle((x, 170, x + 480, 787), radius=13, fill="#162434")
        label(d, (x + 16, 200), names[j], 24, palette[j])
        label(d, (x + 464, 200), subtitle[j], 17, muted, "Heavy", "rm")
    label(
        d,
        (52, 853),
        "视觉组使用实时图像、手部状态和给定目标"
        if cam
        else "状态输入含物体和目标坐标。  成功后保留最后画面",
        22,
        muted,
    )
    label(d, (1548, 853), "24 SIM STEPS / S     •     SAME INITIAL SCENE", 18, muted, "Heavy", "rm")
    for k in range(-11, n + 31):
        i = max(0, min(k, n))
        img = base.copy()
        d = ImageDraw.Draw(img)
        for j, (rgb, rewards, ok) in enumerate(batch):
            x = 52 + j * 508
            t = min(i, len(rewards))
            img.paste(Image.fromarray(rgb[t]), (x, 231))
            stop = t == len(rewards)
            result = ("成功" if ok else "超时") if stop else "执行中"
            color = (green if ok else peach) if stop else muted
            d.rectangle((x, 711, x + 479, 714), fill="#2B3D4C")
            if t:
                d.rectangle((x, 711, x + int(479 * t / n), 714), fill=palette[j])
            label(d, (x + 15, 751), result, 22, color)
            label(d, (x + 146, 751), f"STEP  {t:03}", 18, white, "Heavy")
            r = 0.0 if t == 0 else rewards[t - 1]
            label(d, (x + 464, 751), f"REWARD   {r:.2f}", 18, muted, "Bold", "rm")
        if k == max(len(batch[1][1]), len(batch[2][1])):
            img.save(OUT / (task + ("-vision" if cam else "") + ".png"))
        yield img


def encode(task, cam=False):
    name = task + ("-vision" if cam else "")
    tmp = OUT / (name + ".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1600x900",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for im in frames(task, cam):
            process.stdin.write(im.tobytes())
        process.stdin.close()
        assert process.wait() == 0
    tmp.replace(OUT / f"{name}.mp4")
    print(name)


if __name__ == "__main__":
    if "vision" in sys.argv:
        encode("push-v3", True)
    else:
        for task in TASKS:
            encode(task)
        listing = OUT / "chapters.txt"
        listing.write_text("".join(f"file '{t}.mp4'\n" for t in TASKS))
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(OUT / "MetaWorld.mp4"),
            ],
            check=True,
        )
