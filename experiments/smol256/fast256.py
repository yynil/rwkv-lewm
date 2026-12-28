"""Apply the same visual execution schedule to every 256 px seed."""
import argparse
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
import paired256 as base
from paired256 import w

SWITCH = 10
CHUNK = 64
PARENT = "b31192797b4c7a8558c6706cbf12fd5b8378381434de27e9c0ecf5dd379fead6"
POSITIONS = {}


def cached_grid(visual, rgb):
    """Only base.grid calls the tower here, always square with no padding."""
    emb = visual.embeddings
    key = (visual.device, emb.patch_size, emb.num_patches_per_side)
    assert 1 <= len(rgb) <= CHUNK and key[1:] == (16, 32)
    if key not in POSITIONS:
        captures = []

        def capture(module, args):
            captures.append(args[0].detach())

        with emb.position_embedding.register_forward_pre_hook(capture):
            output = base.grid(visual, rgb)
        ids, = captures
        assert ids.shape == (len(rgb), 256) and torch.equal(ids, ids[:1].expand_as(ids))
        POSITIONS[key] = ids[:1].repeat(CHUNK, 1)
        return output

    def fixed(pixel_values, patch_attention_mask):
        assert pixel_values.shape == (len(rgb), 3, 256, 256)
        assert patch_attention_mask.shape == (len(rgb), 16, 16)
        x = emb.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        # Recompute the embedding lookup on live weights, including its gradient.
        return x + emb.position_embedding(POSITIONS[key][:len(rgb)])

    with patch.object(emb, "forward", fixed):
        return base.grid(visual, rgb)


def verify_cache(seed):
    model = w.model(seed).train()
    v = model.visual
    g = torch.Generator().manual_seed(seed)
    for n in (64, 7):
        x = torch.randint(256, (n, 224, 224, 3), dtype=torch.uint8, generator=g)
        with torch.no_grad():
            cached_grid(v, x)
        dy = torch.randn(n, 192, generator=g).cuda()
        model.zero_grad(set_to_none=True)
        y = model.encoder(base.grid(v, x))
        y.backward(dy)
        expected = [p.grad.clone() for p in v.parameters()]
        model.zero_grad(set_to_none=True)
        z = model.encoder(cached_grid(v, x))
        z.backward(dy)
        assert torch.equal(y, z) and len(expected) == 197
        assert all(torch.equal(p.grad, a) for p, a in zip(v.parameters(), expected, strict=True))
        print("exact cached output and 197 gradients", n, flush=True)


def reference(rank):
    """One disposable old-path update on the identical next batch and RNG."""
    seed = w.SEEDS[rank]
    folder = w.ROOT / "runs" / str(seed)
    state = w.make(seed)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        (Path(tmp) / "world-last.pt").hardlink_to(folder / "world-last.pt")
        rows = w.restore(Path(tmp), state, w.config(seed))
    assert len(rows) == SWITCH - 1 and w.CHUNK == 16
    ids, anchor = next(islice(w.cur.schedule(1), SWITCH - 1, None))
    b = w.batch(ids, 64, anchor, w.manifests()["train"])
    r = w.update(state, b, True)
    w.atomic(folder / "reference-010.json", dict(seed=seed, step=SWITCH, ids=ids.tolist(),
                                               anchor=anchor, layout=w.config(seed)["layout"], **r))
    print("disposable step", SWITCH, r["loss"], r["pred"], flush=True)


@contextmanager
def schedule(policy):
    parent, restore, update = w.config, w.restore, w.update
    assert w.sha(base.__file__) == PARENT and w.CHUNK == 16
    step = 0

    def config(seed):
        cfg = parent(seed)
        assert cfg["visual_chunk"] == 16 and cfg["experiment_sha"] == PARENT
        return dict(cfg, visual_chunk=CHUNK, visual_switch=SWITCH,
                    initial_chunk=16, fixed_position_ids=True, execution_sha=w.sha(__file__))

    def resume(out, state, cfg):
        nonlocal step
        ck = out / "world-last.pt"
        if ck.exists():
            meta = torch.load(ck, weights_only=True, map_location="cpu", mmap=True)
            if meta["spec"] != cfg:
                legacy = parent(cfg["seed"])
                assert meta["spec"] == legacy and meta["step"] == len(meta["rows"]) == SWITCH - 1
                cfg = legacy
            del meta
        records = restore(out, state, cfg)
        step = len(records)
        print("restored cursor", step, "visual switch at", SWITCH, flush=True)
        return records

    def run(state, batch, check):
        nonlocal step
        step += 1
        active = step >= SWITCH
        n = CHUNK if active else 16
        with patch.object(w, "CHUNK", n), patch.object(w, "visual_grid", cached_grid if active else base.grid):
            r = update(state, batch, check or step == SWITCH)
        return dict(r, visual_chunk=n, fixed_position_ids=active)

    with patch.object(w, "config", config), patch.object(w, "restore", resume), \
            patch.object(w, "update", run), patch.object(w, "visual_grid", cached_grid), \
            patch.object(policy, "config", config), patch.object(policy, "CHUNK", CHUNK), \
            patch.object(policy, "visual_grid", cached_grid):
        yield


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=base.LAYOUT)
    p.add_argument("phase", choices=("cache", "reference", "world", "test-policy", "policy"))
    p.add_argument("rank", type=int, choices=range(4))
    a = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with base.experiment(a.arm) as policy:
        if a.phase == "cache":
            verify_cache(w.SEEDS[a.rank])
        elif a.phase == "reference":
            reference(a.rank)
        else:
            with schedule(policy):
                if a.phase == "world":
                    base.train(a.rank)
                elif a.phase == "test-policy":
                    import test_policy_d
                    test_policy_d.check()
                else:
                    policy.main(a.rank)


if __name__ == "__main__":
    main()
