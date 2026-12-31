"""First eight actions from identical SFT prefixes at round 24. Change only reward-trained weights and replanning."""

import sys
import time

import numpy as np
from branchsim import BranchPool


def policy(actor, tag):
    version, method, seed = tag.split("-")
    ck = torch.load(W / "parents" / f"{tag}.pt", weights_only=True, mmap=True, map_location="cpu")
    ref = read(F / "rl2" / f"{method}-{seed}" / "spec.json")
    assert ck["step"] == 24 and ck["spec"]["parent_step"] == 40000
    if version == "rl2":
        assert (
            ck["spec"] == ref
            and read(F / "rl2" / f"{method}-{seed}" / "eval-00024.json")["sha"] == ck["sha"]
        )
    else:
        assert ck["spec"] == read(W / "live" / f"{method}-{seed}" / "spec.json")
        assert all(ck["spec"][k] == v for k, v in ref.items() if k not in ("code", "reward"))
    pars = actor.net.parameters_for_sft()
    assert list(pars) == list(ck["master"])
    for k, t in pars.items():
        t.copy_(ck["master"][k])
    assert ck["sha"] == tr.digest(tr.saved_state(actor.net))
    print("policy", tag, ck["sha"][:14], flush=True)
    return ck["sha"]


def rollout(actor, items, cache, pool):
    n = len(items)
    pool.send("init", [(x.scene, x.a, x.s[-1], x.rgb[-1]) for x in items] * 2)
    z = cache["z"].cuda()
    hist = cache["d"].cuda()
    state = cache["state"]

    def plan(rgb, pos, phase, d):
        v = actor.front(torch.from_numpy(rgb))
        cur = actor.world.encode(v)[1]
        _, s = actor.world.step(
            z[:, phase], tree_map(lambda x: x[:, phase].contiguous().cuda(), state), d
        )
        w = actor.query(cur, s)
        p = (torch.as_tensor(pos, dtype=torch.float32, device="cuda") - actor.pm) / actor.ps
        action = actor.net.plan(v, w, p, branch.draw(items, phase))
        return (action * actor.ad + actor.am).cpu().numpy()

    rgb = np.stack([x.rgb[-1] for x in items])
    pos = np.stack([x.p[-1] for x in items])
    cmds = np.tile(plan(rgb, pos, 0, hist)[:, :8], (2, 1, 1))
    assert all(pool.get())
    init = np.array([x.c for x in items] * 2)
    offset = []
    pos = np.tile(pos, (2, 1))
    done = np.zeros(2 * n, bool)
    rows = []
    valid = []
    for h in range(8):
        if h == 4:
            assert np.array_equal(rgb[:n], rgb[n:]) and np.array_equal(done[:n], done[n:])
            d = torch.cat(
                (hist[:, -1:], torch.as_tensor(np.stack(offset, 1), device="cuda")), dim=1
            )
            cmds[n:, 4:] = plan(rgb[n:], pos[n:], 4, d)[:, :4]
        if h < 4:
            np.testing.assert_array_equal(cmds[:n, h], cmds[n:, h])
            offset.append((cmds[n:, h] - pos[n:]).astype(np.float32))
        valid.append(~done)
        rgb, pos, c, _hit, done = pool.step(cmds[:, h])
        if h < 4:
            np.testing.assert_allclose(c[:n], c[n:], rtol=0, atol=1e-10)
        rows.append(c)
    y = np.stack(rows, 1).reshape(2, n, 8)
    return {
        "cover": y,
        "hit": (y > 0.95).any(-1),
        "active": np.stack(valid, 1).reshape(2, n, 8),
        "start": init.reshape(2, n),
        "act": cmds.reshape(2, n, 8, 2),
        "ids": [x.eid for x in items],
        "scene": [x.scene for x in items],
        "time": [x.t for x in items],
    }


def main(tags, extend):
    actor = actor_setup()
    pool = BranchPool(10)
    try:
        for tag in tags:
            sha = policy(actor, tag)
            src = tag.split("-")[-1]
            records0 = list(records(src))
            bs = [
                torch.load(
                    W / "bank" / f"first-{src}-{j}.pt", map_location="cpu", weights_only=True
                )
                for j in range(0, len(records0), 16)
            ]
            assert [x for b in bs for x in b["ids"]] == [x.eid for x in records0]
            allx = tree_map(
                lambda *xs: torch.cat(xs), *[{k: b[k] for k in ("state", "z", "d")} for b in bs]
            )
            for j in range(0, len(records0), 48):
                target = W / ("extended" if extend else "r24") / f"{tag}-{j:03d}.npz"
                if target.exists():
                    continue
                start = time.monotonic()
                items = records0[j : j + 48]
                cache = tree_map(lambda x, j=j: x[j : j + 48], allx)
                if extend:
                    with np.load(W / "r24" / target.name) as saved:
                        assert str(saved["sha"]) == sha and str(saved["policy"]) == tag
                        assert saved["ids"].tolist() == [x.eid for x in items]
                        result = branch.run(
                            actor, src, items, cache, pool, "extend", tag, prefix=saved["act"]
                        )
                        np.testing.assert_array_equal(result["active"][:, :, :8], saved["active"])
                        np.testing.assert_allclose(
                            result["cover"][:, :, :8], saved["cover"], atol=1e-10, rtol=0
                        )
                        np.testing.assert_array_equal(result["act"][:, :, :8], saved["act"])
                        del result["policy"]
                else:
                    result = rollout(actor, items, cache, pool)
                tmp = target.with_suffix(".part")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, **result, policy=tag, sha=sha)
                tmp.replace(target)
                print(
                    tag,
                    j,
                    len(result["ids"]),
                    result["hit"].sum(1),
                    round(time.monotonic() - start, 1),
                    time.strftime("%T"),
                    flush=True,
                )
    finally:
        pool.close()


if __name__ == "__main__":
    import branch
    from warm import F, W, actor_setup, read, records, torch, tr, tree_map

    branch.torch = torch
    branch.tree_map = tree_map
    extend = sys.argv[1] == "--extend"
    (W / ("extended" if extend else "r24")).mkdir(exist_ok=True)
    with torch.no_grad():
        main(sys.argv[2:] if extend else sys.argv[1:], extend)
