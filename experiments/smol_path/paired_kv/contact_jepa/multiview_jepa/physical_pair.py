"""Measure one- and two-camera physics directly. No task, goal, or planner."""

import argparse
from pathlib import Path
import torch
from studio import load, cameras, render, draw
from bank import sha, atomic_json
from video_check import interventions, truth, quality, real, report, delta, yaw
from jeplan import load_net
from looks import parameters


def two_views(states, kind):
    n = len(states)
    t = torch.arange(-2, 1, device="cuda")[None].expand(n, -1)
    label = "unseen" if kind == "steep" else "moving"
    paths = torch.stack([cameras(draw(n), t, label) for _ in range(2)], 2)
    look = None
    if kind == "mix":
        look = parameters(draw(n), t, "mix")[:, :, None].expand(-1, -1, 2, -1)
    return render(states[:, :, None].expand(-1, -1, 2, -1), paths, style=look)


def encodings(net, pair):
    n = len(pair)
    p, z, ps, zs, _ = net.views(pair.flatten(0, 1))
    for key, pos, latent in [("one", ps[:, 0], zs[:, 0]), ("two", p, z)]:
        yield key, real(pos.view(n, 3, 6)), latent.view(n, 3, 192)


def forecasts(net, clips, kind):
    s, a, _ = clips
    target = truth(s[:, [3, 4, 6]])
    initial = truth(s[:, 2:3]).expand_as(target)
    true_change = delta(yaw(target), yaw(initial))
    turned = true_change.abs() > 1
    torch.manual_seed(77584)
    items = {"one": {}, "two": {}}
    for idx in torch.arange(len(s), device="cuda").split(96):
        rgb = two_views(s[idx, :3], kind)
        cmd = a[idx]
        alt = cmd.clone()
        alt[:, 2:] = a[(idx + 673) % len(s), 2:]
        for key, pose, z in encodings(net, rgb):
            d = items[key]
            d.setdefault("hold", []).append(pose[:, 2:3].expand(-1, 3, -1))
            for k, u in [("actual", cmd), ("shuffled", alt)]:
                d.setdefault(k, []).append(real(net.decoder(net.predict(z, u))))
    result = dict(
        n=len(s),
        horizon=[1, 2, 4],
        turned=turned.sum(0).tolist(),
        oracle_hold=quality(initial, target),
    )
    for key, d in items.items():
        allp = {k: torch.cat(v) for k, v in d.items()}
        result[key] = {k: quality(p, target) for k, p in allp.items()}
        for name in ("actual", "shuffled"):
            change = delta(yaw(allp[name]), yaw(allp["hold"]))
            result[key][name]["turn_accuracy"] = (
                (turned & (change * true_change > 0)).sum(0) / turned.sum(0)
            ).tolist()
    return result


def branches(net, probe, kind):
    s, cmd, t = probe
    torch.manual_seed(77257)
    cat = {"one": [], "two": []}
    for idx in torch.arange(len(s), device="cuda").split(80):
        rgb = two_views(s[idx, None].expand(-1, 3, -1), kind)
        for key, _, z in encodings(net, rgb):
            z = z[:, None].expand(-1, 5, -1, -1).flatten(0, 1)
            pred = net.predict(z, cmd[idx].flatten(0, 1))[:, 2]
            cat[key].append(real(net.decoder(pred).view(len(idx), 5, 6)))
    return {k: report(torch.cat(v), truth(t)) for k, v in cat.items()}


@torch.inference_mode()
def main(root, clips):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    held = load(clips, True)
    probe = interventions()
    for name in ["multi", "wide"]:
        path = root / name / "last.pt"
        m = load_net(path)
        d = dict(model=sha(path))
        for kind in ["moving", "mix", "steep"]:
            d[kind] = dict(
                probe=branches(m, probe, kind), forecast=forecasts(m, held, kind)
            )
            x = d[kind]["forecast"]["two"]
            print(
                name,
                kind,
                d[kind]["probe"]["two"]["turn_sign_accuracy"],
                *[x[k]["xy"][-1] for k in ("actual", "shuffled", "hold")],
                flush=True,
            )
        atomic_json(root / name / "pair_metrics.json", d)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["root", "clips"]:
        p.add_argument(name, type=Path)
    main(**vars(p.parse_args()))
