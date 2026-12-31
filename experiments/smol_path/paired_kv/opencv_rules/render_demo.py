"""Render three unmodified PushT rollouts. The overlay is applied after acting."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import argparse
import subprocess
from functools import lru_cache
from pathlib import Path
import cv2
import gymnasium as gym
import gym_pusht  # noqa: F401
from PIL import Image, ImageDraw, ImageFont
from expert import Rules, CONTACT

INK = "#102939"
MUTED = "#516E7A"
TEAL = "#047F73"
ORANGE = "#CD531C"
H = 844
W = 1480
SEEDS = [44113, 44114, 44115]


@lru_cache(maxsize=20)
def font(n, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        os.getenv("PUSHT_CJK", f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc"),
        n,
        index=2,
    )


def label(d, x, y, s, size=22, color=INK, bold=False, anchor="lm"):
    d.text((x, y), s, font=font(size, bold), fill=color, anchor=anchor)


def rollout(seed, frames=None, actions=None):
    policy = Rules()
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos")
    obs, _ = env.reset(seed=seed)
    seq = []
    cover = None
    for t in range(300):
        rgb = obs["pixels"].copy()
        if frames is not None:
            assert rgb.tobytes() == frames[t].tobytes()
            rgb = frames[t]
        action = policy.act(rgb.copy())
        if actions is not None:
            assert action.tobytes() == actions[t].tobytes()
            action = actions[t]
        trace = policy.trace.copy()
        seq.append((rgb, trace, cover, False))
        obs, _, ok, timeout, info = env.step(action)
        cover = info["coverage"]
        if ok or timeout:
            final = obs["pixels"].copy()
            if frames is not None:
                assert len(actions) == t + 1 == len(frames) - 1
                assert final.tobytes() == frames[-1].tobytes()
                final = frames[-1]
            seq.append((final, {}, cover, ok))
            break
    env.close()
    print(seed, len(seq) - 1, round(cover, 5), ok, flush=True)
    return seq


def card(img, d, x, seed, steps, j):
    t = min(len(steps) - 1, max(0, j))
    rgb, tr, cov, win = steps[t]
    final = t == len(steps) - 1
    d.rounded_rectangle([x, 137, x + 456, 794], 21, fill="#FFFFFF", outline="#CCDCDD", width=2)
    label(d, x + 20, 172, f"场景  {seed}", 22, INK, True)
    label(d, x + 434, 172, f"第 {t} 步", 21, MUTED, anchor="rm")
    y = 204
    ox = x + 20

    def xy(z):
        return (int(ox + z.real * 416 / 512), int(y + z.imag * 416 / 512))

    img.paste(
        Image.fromarray(cv2.resize(rgb, (416, 416), interpolation=cv2.INTER_NEAREST)), (ox, y)
    )
    if tr and "k" in tr:
        z = tr["c"] + tr["u"] * CONTACT[tr["k"]]
        px, py = xy(z)
        qx, qy = xy(tr["c"] + tr["u"] * tr["target"])
        d.line([xy(tr["a"]), (qx, qy)], fill=ORANGE, width=2)
        d.ellipse((px - 6, py - 6, px + 6, py + 6), outline=ORANGE, width=3)
    state = {
        "push": "推送",
        "release": "脱离接触",
        "route": "绕行定位",
        "back": "后退调整",
        "escape": "离开边界",
        "recover": "重选接触点",
    }.get(tr.get("state"), "调整位置")
    if final:
        state = "到达目标" if win else "达到步数上限"
    label(d, x + 20, 652, state, 23, TEAL if win else INK, True)
    label(
        d,
        x + 435,
        652,
        (f"{cov:.3%}" if win else f"{cov:.1%}") if cov is not None else "—",
        28,
        TEAL if win else INK,
        True,
        anchor="rm",
    )
    d.rounded_rectangle([x + 20, 686, x + 436, 746], 7, fill="#F2F6F6")
    d.line([x + 20, 689, x + 436, 689], fill="#7CACA4", width=1)
    if t > 1:
        points = [
            (x + 20 + (416 * i) / max(len(steps) - 1, 60), 746 - 60 * v[2])
            for i, v in enumerate(steps[1 : t + 1], 1)
        ]
        d.line(points, fill=TEAL, width=3)
    label(d, x + 20, 768, "实际覆盖率", 17, MUTED)
    label(d, x + 435, 768, "目标 > 95%", 17, MUTED, anchor="rm")


def lerobot_scenes():
    """Keep LeRobot frames and actions. Derive the overlay only after evaluation."""
    from lerobot.envs import close_envs, make_env, make_env_pre_post_processors
    from lerobot.envs.configs import PushtEnvConfig
    from lerobot.scripts.lerobot_eval import eval_policy
    from lerobot.utils.constants import ACTION, OBS_IMAGE

    from lerobot_policy import RulePolicy, decode_rgb, processors

    cfg = PushtEnvConfig()
    policy = RulePolicy()
    envs = make_env(cfg, n_envs=len(SEEDS))
    try:
        result = eval_policy(
            envs[cfg.task][0],
            policy,
            *make_env_pre_post_processors(cfg, policy.config),
            *processors(),
            n_episodes=len(SEEDS),
            start_seed=SEEDS[0],
            return_episode_data=True,
        )
    finally:
        close_envs(envs)
    data = result["episodes"]
    scenes = []
    for i, (seed, row) in enumerate(zip(SEEDS, result["per_episode"], strict=True)):
        assert seed == row["seed"] and i == row["episode_ix"]
        selected = data["episode_index"] == i
        frames = decode_rgb(data[OBS_IMAGE][selected])
        actions = data[ACTION][selected][:-1].numpy()
        scene = rollout(seed, frames, actions)
        assert bool(scene[-1][-1]) == row["success"]
        scenes.append(scene)
    return scenes


def main(output, lerobot=False):
    assert not Path(output).exists()
    scenes = lerobot_scenes() if lerobot else [rollout(i) for i in SEEDS]
    source = "LeRobot" if lerobot else "Gym"
    args = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-framerate",
        "6",
        "-i",
        "-",
        "-an",
        "-threads",
        "4",
        "-vcodec",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "24",
        "-movflags",
        "+faststart",
        output,
    ]
    p = subprocess.Popen(args, stdin=subprocess.PIPE)
    try:
        for j in range(-5, max(map(len, scenes)) + 10):
            img = Image.new("RGB", (W, H), "#EEF4F4")
            d = ImageDraw.Draw(img)
            label(d, 37, 51, f"{source} PushT    /    纯视觉规则控制", 38, INK, True)
            label(
                d,
                40,
                101,
                "每步只看 96 × 96 RGB 画面     ·     橙圈标出计划接触位置     ·     覆盖率只用于评分",
                21,
                MUTED,
            )
            label(d, W - 38, 51, "OpenCV   +   NumPy", 26, TEAL, True, anchor="rm")
            label(d, W - 38, 101, "固定目标   /   0.6 倍速", 20, MUTED, anchor="rm")
            for i, (seed, steps) in enumerate(zip(SEEDS, scenes, strict=True)):
                card(img, d, 34 + 478 * i, seed, steps, j)
            label(
                d,
                37,
                818,
                f"{source} PushT    ·    三个独立演示场景    ·    颜色、形状和目标位置为任务先验",
                17,
                MUTED,
            )
            p.stdin.write(img.tobytes())
    finally:
        p.stdin.close()
        if p.wait() != 0:
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--lerobot", action="store_true", help="Use LeRobot eval_policy frames")
    args = parser.parse_args()
    main(args.output, args.lerobot)
