"""Audit previous demos using the original renderer. No audit signal enters inference."""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from policy import serve
from bank import sha, atomic_json
from eval_rgb import scene


def audit(name, folder, world):
    meta = json.loads((folder / (name + ".json")).read_text())
    path = folder / ("styled" if meta.get("styled") else "video") / "encoder.pt"
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    worker = ctx.Process(target=serve, args=(child, path, world))
    worker.start()
    child.close()
    import torch
    from studio import cameras, render
    import av

    try:
        assert parent.recv() == ("ready", sha(path)) and sha(path) == meta["encoder"]
        parent.send((None, 1))
        seed = meta["seed"]
        u = torch.tensor(
            np.random.default_rng(seed + 8100000).uniform(-1, 1, (1, 16)),
            device="cuda",
            dtype=torch.float32,
        )
        env, _, info = scene(seed, False)
        field = None
        if meta.get("styled"):
            from looks import parameters

            profile = torch.tensor(
                np.random.default_rng(seed + 5800000).uniform(-1, 1, (1, 16)),
                device="cuda",
                dtype=torch.float32,
            )
            field = parameters(profile, torch.arange(301, device="cuda"), "mix")[0]
        obs = []
        peak = 0.0
        for i in range(meta["steps"] + 1):
            state = torch.tensor(
                [[*info["block_pose"], *info["pos_agent"]]],
                device="cuda",
                dtype=torch.float32,
            )
            pp = cameras(u, torch.tensor([i], device="cuda"), "moving")[:, 0]
            look = field[i : i + 1] if field is not None else None
            img = render(state, pp, style=look)
            # Render again with only the T taken out of the scene.
            ablated = state.clone()
            ablated[:, 0] = 4000
            bg = render(ablated, pp, style=look)
            mask = (img.float() - bg).abs().amax(3)[0] > 12
            obs.append((img[0].cpu().numpy(), mask.cpu().numpy()))
            if i == meta["steps"]:
                break
            parent.send(([0], obs[-1][0][None]))
            actions, _ = parent.recv()
            _, _, done, cut, info = env.step(actions[0])
            peak = max(peak, float(info["coverage"]))
            assert (done or cut) == (i + 1 == meta["steps"])
        assert abs(peak - meta["peak"]) < 1.0e-6
        env.close()
    finally:
        if worker.is_alive():
            parent.send(None)
        parent.close()
        worker.join(10)
        if worker.is_alive():
            worker.terminate()
    assert worker.exitcode == 0
    imgs, masks = map(np.stack, zip(*obs))
    area = masks.sum((1, 2))
    edges = masks[:, [0, -1], :].any((1, 2)) | masks[:, :, [0, -1]].any((1, 2))
    match = []
    contrast = []
    with av.open(str(folder / (name + ".mp4"))) as h:
        for f in h.decode(video=0):
            a = (
                f.to_ndarray(format="rgb24")[88:472, 384:768]
                .reshape(96, 4, 96, 4, 3)
                .mean(axis=(1, 3))
            )
            i = int(np.clip(np.round((f.time - 0.8) * 8), 0, len(imgs) - 1))
            low = max(0, i - 2)
            high = min(i + 3, len(imgs))
            err = np.abs(imgs[low:high] - a).mean((1, 2, 3))
            j = low + np.argmin(err)
            match.append(float(err.min()))
            contrast.append(float(np.median(a[~masks[j]]) - np.median(a[masks[j]])))
    return dict(
        seed=seed,
        raw_frames=len(obs),
        recorded_frames=len(match),
        min_visible_pixels=int(area.min()),
        max_visible_pixels=int(area.max()),
        touch_edge_steps=np.flatnonzero(edges).tolist(),
        missing_frames=int((area == 0).sum()),
        min_luma_difference=min(contrast),
        max_frame_rgb_mae=max(match),
        goal_shown=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("folder", "world", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    data = {}
    for name in ("multiview", "textures", "replay"):
        data[name] = audit(name, a.folder, a.world)
        print(name, str(data[name])[:390], flush=True)
    atomic_json(a.out, data)
