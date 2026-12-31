"""Check packed phase histories against one-stream execution and the original midpoint commands."""

import numpy as np
from torch.utils._pytree import tree_flatten
from warm import W, actor_setup, load_actor, records, torch, tree_map


@torch.no_grad()
def check(actor, source, mode):
    load_actor(actor, source)
    recs = list(records(source, mode))
    store = torch.load(W / "bank" / f"{mode}-{source}-0.pt", map_location="cpu", weights_only=True)
    first = recs[0]
    n = len(store["ids"])
    x = torch.from_numpy(np.concatenate([i.rgb[:-1] for i in recs[:n]]))
    obs = [
        actor.world.encode(actor.front(o))[1] for o in x[: ((first.t + 47) // 48) * 48].split(48)
    ]
    z = torch.cat(obs)[: first.t]
    d = torch.as_tensor((first.a - first.p[:-1]).astype(np.float32), device="cuda")
    states = [None] * 5
    for t in range(5, first.t):
        _, states[t % 5] = actor.world.step(z[t - 5 : t - 4], states[t % 5], d[None, t - 5 : t])
    diff = 0
    assert torch.equal(store["d"][0], d[-5:].cpu()) and torch.equal(store["z"][0], z[-5:].cpu())
    for i in range(5):
        ref = states[(first.t + i) % 5]
        accelerated = tree_map(lambda x, i=i: x[0:1, i].cuda(), store["state"])
        for a, b in zip(tree_flatten(ref)[0], tree_flatten(accelerated)[0], strict=True):
            assert a.shape == b.shape
            diff = max(diff, (a.float() - b.float()).abs().max().item())
        # Rebuild this one history with exactly the packed implementation's batch shape.
        instate = None
        count = first.t - 5 + i
        for j in range(count % 5, count, 5):
            _, instate = actor.world.step(
                z[j : j + 1].expand(n * 5, -1).contiguous(),
                instate,
                d[None, j : j + 5].expand(n * 5, -1, -1).contiguous(),
            )
        for a, b in zip(tree_flatten(instate)[0], tree_flatten(accelerated)[0], strict=True):
            torch.testing.assert_close(a[i : i + 1], b, rtol=0, atol=0)
    print("ok", source, mode, first.t, "five phases", diff, flush=True)
    if mode == "mid":
        saved = sorted((W / "branch").glob("mid-" + source + "-*.npz"))
        ref = {x.eid: x for x in recs}
        total = 0
        for file in saved:
            with np.load(file) as y:
                for i, key in enumerate(y["ids"]):
                    r = ref[key]
                    k = min(4, len(r.tail))
                    np.testing.assert_array_equal(y["act"][0, i, :k], r.tail[:k])
                    np.testing.assert_allclose(y["start"][0, i], r.c, atol=1e-12)
                    total += 1
        assert total == len(recs)
        print("midpoint commands", total)


if __name__ == "__main__":
    actor = actor_setup()
    for mode in ("first", "mid"):
        for source in (
            ["D-1000", "Drep-2000", "1000", "2000"] if mode == "first" else ["1000", "2000"]
        ):
            check(actor, source, mode)
