"""A single deterministic RGB rollout, rendered as a synchronized three-view movie."""

from pathlib import Path
import argparse
import multiprocessing as mp
import subprocess
import numpy as np
from policy import serve
from bank import sha, atomic_json
from eval_rgb import scene


def rollout(encoder, world, seed, styled=False):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=serve, args=(child, encoder, world))
    worker.start()
    child.close()
    import torch
    from studio import cameras, render

    try:
        assert parent.recv() == ("ready", sha(encoder))
        parent.send((None, 1))
        u = torch.tensor(
            np.random.default_rng(seed + 8100000).uniform(-1, 1, (1, 16)),
            device="cuda",
            dtype=torch.float32,
        )
        env, _, info = scene(seed, False)
        if styled:
            from looks import parameters

            profile = torch.tensor(
                np.random.default_rng(seed + 5800000).uniform(-1, 1, (1, 16)),
                device="cuda",
                dtype=torch.float32,
            )
            looks = parameters(profile, torch.arange(301, device="cuda"), "mix")[0]
        frames = []
        coverage = []
        done = cut = False
        for i in range(301):
            state = torch.tensor(
                [[*info["block_pose"], *info["pos_agent"]]],
                device="cuda",
                dtype=torch.float32,
            )
            pp = cameras(u, torch.tensor([i], device="cuda"), "moving")[:, 0]
            x = render(state, pp, style=looks[i : i + 1] if styled else None)
            frames.append((state, pp, x))
            if i and (done or cut):
                break
            parent.send(([0], x.cpu().numpy()))
            actions, _ = parent.recv()
            _, _, done, cut, info = env.step(actions[0])
            coverage.append(float(info["coverage"]))
        env.close()
    finally:
        if worker.is_alive():
            parent.send(None)
        parent.close()
        worker.join(15)
        if worker.is_alive():
            worker.terminate()
    assert worker.exitcode == 0
    states, params, rgb = [torch.cat(a) for a in zip(*frames)]
    ref = torch.tensor(
        [0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 0.95, 0.95, 0.95, 0.0, 0.0, 0.91],
        device="cuda",
    ).expand(len(frames), 13)
    side = torch.tensor(
        [0.35, 0.88, 0.08, 3.6, 0.01, 0, 0.04, 0.90, 0.92, 0.96, 0.09, 0.06, 0.78],
        device="cuda",
    ).expand(len(frames), 13)
    audit = render(states, ref, goal=True, side=384, aa=3)
    actual = rgb.repeat_interleave(4, 1).repeat_interleave(4, 2)
    other = render(
        states,
        side,
        goal=True,
        side=384,
        aa=3,
        style=looks[: len(frames)] if styled else None,
    )
    stats = dict(
        seed=seed,
        success=bool(done),
        steps=len(coverage),
        peak=max(coverage),
        tilt_degrees=[
            float(params[:, 1].min() * 180 / np.pi),
            float(params[:, 1].max() * 180 / np.pi),
        ],
        radial=float(params[0, 6]),
        encoder=sha(encoder),
        styled=styled,
    )
    return torch.cat((audit, actual, other), 2).cpu().numpy(), stats


def export(frames, stats, out, font):
    # Only the center panel is used by the controller. No audio track.
    fmt = "pad=1152:528:0:88:color=0x101e2c"
    for x, y, h, s, c in [
        (22, 12, 26, "PushT     /     同一条轨迹，三个机位", "white"),
        (765, 16, 19, "仅中间画面参与决策     ·     RGB  96 × 96", "0x7cebd8"),
        (22, 56, 18, "01    俯视回放  ·  目标示意", "0xbed3ee"),
        (403, 56, 18, "02    策略输入  ·  移动镜头与畸变", "0x7cebd8"),
        (788, 56, 18, "03    侧方回放  ·  观察接触", "0xbed3ee"),
        (
            22,
            490,
            19,
            f"起点  {stats['seed']}       /       {stats['steps']} 步       /       峰值覆盖  {100 * stats['peak']:.2f} %",
            "white",
        ),
        (816, 490, 18, "Gym PushT     ·     3D 合成视角", "0xbed3ee"),
    ]:
        fmt += f",drawtext=fontfile={font}:expansion=none:text='{s}':x={x}:y={y}:fontsize={h}:fontcolor={c}"
    fmt += ",tpad=start_duration=0.8:start_mode=clone:stop_duration=1.5:stop_mode=clone,fps=30,format=yuv420p"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "1152x384",
            "-framerate",
            "8",
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            fmt,
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(out),
        ],
        input=frames.tobytes(),
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("encoder", "world", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--styled", action="store_true")
    p.add_argument("--seed", type=int, default=46000002)
    p.add_argument(
        "--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    a = p.parse_args()
    movie, stats = rollout(a.encoder, a.world, a.seed, a.styled)
    export(movie, stats, a.out, a.font)
    atomic_json(a.out.with_suffix(".json"), stats)
    print(stats)
