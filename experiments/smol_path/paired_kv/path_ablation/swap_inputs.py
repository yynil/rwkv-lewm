"""Change just one input to the frozen expert at the same first decision."""
import os
from pathlib import Path

import numpy as np
import torch

from action_periods import digest
from cadence import base_draws
from path_masks import init_actor, load_weights
from run_paths import checksum, read
from traces import save_once
from verify_paths import PANELS, SEEDS, prefix, verify_file


@torch.no_grad()
def run(root, fresh):
    actor = init_actor(fresh, root)
    entries = []
    for first, subset in PANELS.items():
        banks = list(base_draws(first, actor.pm.device))
        for seed in SEEDS:
            key = load_weights(actor, fresh, root, seed)
            ref = read(fresh / f"study2/Hybrid-{seed}/{subset}-40000.json")
            assert ref["sha"] == key
            for block, bank in enumerate(banks):
                if (root / "STOP").exists() or (fresh / "STOP").exists():
                    raise RuntimeError("Paused")
                # Both full and reset have empty histories at the first decision.
                path = prefix(root, first, seed, block, "reset")
                item = verify_file(path, ref, first, seed, block, "reset")
                record = item["record"]
                assert digest(bank.cpu().numpy()) == record["base_stream"]
                assert digest(bank[0].cpu().numpy()) == record["first_noise_sha"]
                with np.load(path.with_suffix(".npz"), allow_pickle=False) as a:
                    start = np.cumsum(np.r_[0, a["lengths"][:-1] + 1])
                    rgb, agent = a["rgb"][start], a["agent"][start]
                v = actor.front(torch.from_numpy(rgb))
                p = (torch.as_tensor(agent, device=actor.pm.device, dtype=torch.float32) - actor.pm)/actor.ps
                w = actor.query(actor.world.encode(v)[1], None)

                def plan(vision, world):
                    out = actor.net.plan(vision, world, p, bank[0]) * actor.ad + actor.am
                    assert out.shape == (10, 50, 2) and torch.isfinite(out).all()
                    return out.cpu().numpy()

                full = plan(v, w)
                np.testing.assert_array_equal(full, item["plan"])
                # The previous scene in this ten-scene batch supplies a real nonzero input.
                # Text, measured pusher position and flow noise remain those of the receiver.
                sw = plan(v, w.roll(1, 0))
                sv = plan(v.roll(1, 0), w)
                entries.append(dict(first=first, seed=seed, block=block, weight=key,
                                    archive=record["archive"], full=full, swap_w=sw, swap_v=sv))
            print("Verified and swapped", first, seed, flush=True)
    target = root / "swap.npz"
    save_once(target, **{k: np.stack([e[k] for e in entries]) for k in entries[0]})
    print("Verified first plans", 10*len(entries), checksum(target), flush=True)


def check_swaps(root, panels):
    with np.load(root / "swap.npz", allow_pickle=False) as data:
        assert data["full"].shape == data["swap_w"].shape == data["swap_v"].shape == (40,10,50,2)
        assert np.isfinite(data["swap_w"]).all() and np.isfinite(data["swap_v"]).all()
        assert len(panels) == 2 and all(len(b) == 10 for b in panels.values())
        receipts = {}
        for i, (first, seed, block) in enumerate(zip(data["first"],data["seed"],data["block"],strict=True)):
            assert 0 <= block < 10 and first in PANELS and seed in SEEDS
            pair = panels[first][block]
            assert data["archive"][i] == pair[seed, "reset"]["record"]["archive"]
            assert data["weight"][i] == pair[seed, "full"]["record"]["weight"]
            np.testing.assert_array_equal(data["full"][i], pair[seed, "full"]["plan"])
            assert (first,seed,block) not in receipts
            receipts[first,seed,block] = i
        assert len(receipts) == 40
        return {k: np.linalg.norm(data[k][:,:,:8].astype(float)-data["full"][:,:,:8], axis=-1).mean(-1).ravel()
                for k in ("swap_w", "swap_v")}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    run(Path(os.environ["W"]), Path(os.environ["F"]))
