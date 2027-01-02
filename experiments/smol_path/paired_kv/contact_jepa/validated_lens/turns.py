"""Matched counterfactual turns and an example selected before scoring."""

from pathlib import Path
import argparse
import subprocess
import math
import torch
from bank import atomic_json, sha, LENGTH
from jeplan import load_net, predict
from twins import simulate, measure
from bench import calibrated
from studio import render


def playback(s, cmd, end):
    import gymnasium as gym
    import gym_pusht  # noqa:F401

    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    result = []
    for x, y, a, h, k in s.cpu().tolist():
        _, v = env.reset(
            seed=11,
            options=dict(
                reset_to_state=[
                    h,
                    k,
                    x - 45 * math.sin(a),
                    y + 45 * math.cos(a) - 45,
                    a,
                ]
            ),
        )
        track = [[*v["block_pose"], *v["pos_agent"]]]
        for u in cmd[0, 2:].cpu().numpy():
            _, _, _, _, v = env.step(u)
            track.append([*v["block_pose"], *v["pos_agent"]])
        result.append(track)
    env.close()
    states = torch.tensor(result, device="cuda", dtype=torch.float32)
    assert torch.allclose(states[:, -1], end[:, 0], atol=0.05, rtol=0)
    return states


@torch.inference_mode()
def demo(model, out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = load_net(model)
    s, cmd, t, target = simulate(512, 90471)
    assert (s[:, 0, 3:] == s[:, 1, 3:]).all()
    i = int(torch.where((t.abs().amin(1) >= 12) & (s[:, 0, 2].abs() < 0.32))[0][0])
    cams = calibrated(57000000, len(s), "orbit").transpose(1, 2)
    rgb = render(
        s[:, :, None, None].expand(-1, -1, 3, 2, -1),
        cams[:, None, :3].expand(-1, 2, -1, -1, -1),
    )
    z = torch.cat([m.views(x)[1] for x in rgb.flatten(0, 2).split(192)]).view(
        -1, 3, 192
    )
    a = cmd[:, None].expand(-1, 2, -1, -1, -1).flatten(0, 1).cpu().numpy()
    y = predict(m, z, a[..., 0] + 1j * a[..., 1])
    angle = torch.from_numpy(y[:, :, 2, 2]).cuda() / LENGTH * 180 / math.pi
    deg = (angle[:, 0] - angle[:, 1]).view(-1, 2)
    meta = dict(
        model=sha(model),
        probe=measure(deg, t),
        index=i,
        forecast=deg[i].tolist(),
        actual=t[i].tolist(),
    )
    print(meta, flush=True)
    states = playback(s[i], cmd[i], target[i])
    ref = torch.tensor(
        [0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 0.95, 0.95, 0.95, 0.0, 0.0, 1.0],
        device="cuda",
    )
    board = render(states, ref.expand(2, 5, -1), side=440, aa=3)
    views = render(
        states[:, :, None].expand(-1, -1, 2, -1), cams[i, 2:7].expand(2, -1, -1, -1)
    )
    assert torch.equal(views[:, 0], rgb[i, :, 2])
    movie(
        out,
        board.cpu().numpy(),
        views.cpu().numpy(),
        cmd[i].cpu().numpy(),
        deg[i].tolist(),
        t[i].tolist(),
    )
    atomic_json(out.with_suffix(".json"), meta)


def movie(path, board, views, cmd, guess, actual):
    from PIL import Image, ImageDraw, ImageFont

    fs = {
        i: ImageFont.truetype(
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", i
        )
        for i in (21, 25, 28, 34, 39)
    }
    white, teal, muted, gold = "#f2f4fa", "#63ead0", "#b4c7d9", "#ffc276"

    def readable(d):
        return ("顺时针" if d > 0 else "逆时针") + f"  {abs(d):.1f}°"

    def compose(step, phase):
        canvas = Image.new("RGB", (960, 1112), "#101f2f")
        d = ImageDraw.Draw(canvas)

        def label(x, y, s, h=25, c=white):
            d.text((x, y), s, font=fs[h], anchor="lt", fill=c)

        label(24, 27, "PushT     /     同一推杆，同一个动作", 34, teal)
        label(24, 89, "只把 T 块挪到另一边，推一下，会往哪边转？", 39)
        label(24, 166, "左侧实验", 28, muted)
        label(491, 166, "右侧实验", 28, muted)
        for i, x in enumerate([24, 491]):
            canvas.paste(Image.fromarray(board[i, step]), (x, 216))
            for j in range(2):
                im = Image.fromarray(views[i, step, j]).resize(
                    (216, 216), resample=Image.Resampling.NEAREST
                )
                canvas.paste(im, (x + 224 * j, 726))
                label(x + 224 * j, 686, "相机 " + ("A" if j == 0 else "B"), 21, muted)
            if phase < 2:
                ax, ay = cmd[0, 1]
                bx, by = cmd[0, 2]
                a = math.atan2(by - ay, bx - ax)
                p = (x + 220 + (ax - 256) * 220 / 256, 436 + (ay - 256) * 220 / 256)
                q = (p[0] + 60 * math.cos(a), p[1] + 60 * math.sin(a))
                d.line([p, q], fill="#dc672b", width=7)
                d.polygon(
                    [q]
                    + [
                        (q[0] - 19 * math.cos(a + j), q[1] - 19 * math.sin(a + j))
                        for j in (-0.48, 0.48)
                    ],
                    fill="#dc672b",
                )
            label(
                x,
                971,
                ("预测   " + readable(guess[i])) if phase > 0 else "先猜一下方向",
                28,
                teal,
            )
            if phase == 3:
                label(x, 1020, "实测   " + readable(actual[i]), 28, gold)
        label(
            24,
            1073,
            "上方为俯视示意，下方为两路 RGB。角度相对不动的对照计算。",
            21,
            muted,
        )
        return canvas

    ff = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "960x1112",
        "-framerate",
        "8",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "fps=24,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-threads",
        "3",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(ff, stdin=subprocess.PIPE) as vid:
        for step, phase, count in [
            (0, 0, 24),
            (0, 1, 18),
            *((s, 2, 6) for s in range(1, 5)),
            (4, 3, 30),
        ]:
            im = compose(step, phase)
            if phase == 0:
                im.save(path.with_suffix(".png"))
            vid.stdin.write(im.tobytes() * count)
    assert vid.returncode == 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("model", "out"):
        p.add_argument(k, type=Path)
    demo(**vars(p.parse_args()))
