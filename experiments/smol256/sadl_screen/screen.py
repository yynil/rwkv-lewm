"""Seed-1000, world-only SADL sweep. All model code and the training loop stay pinned."""
import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import fast256 as fast
import overlap256 as io
from fast256 import base, w
from audit_screen import ROOT, PLAN, SEED, check_first, gate, run_dir, verify_trial


class WeightedUpdate(w.FullUpdate):
    """The parent INTACT penalty and RGB update assert a literal 0.01."""

    def penalty(self):
        sig, info = self.bridge.evaluate(self.h, self.z, self.counts, self.stream)
        raw, weighted = info["spectral_penalty"], info["rvp_loss"]
        torch.testing.assert_close(weighted.detach(), raw * self.bridge.bridge_weight,
                                   rtol=1e-6, atol=1e-8)
        total = self.mse + w.cur.hm.SIG_WEIGHT * sig + self.intent + weighted
        self.stats.update(supply=info["mincut_capacity"], demand=info["target_capacity"],
                          loss=total.detach(), sig=sig.detach(), sadl_raw=raw, sadl=weighted.detach())
        if self.check:
            # Observe the bridge's own gradient on H without accumulating into .grad.
            g, = torch.autograd.grad(weighted, self.h, retain_graph=True)
            self.stats["sadl_h_grad"] = g.norm().detach()
        total.backward()
        self.stats["actor_grad"] = self.m.intent_actor.net[-1].weight.grad.norm()
        if self.check:
            assert self.stats["actor_grad"] > 0
        # The inherited curriculum heads already backpropagate the multiscale term.
        self.stats["loss"] = self.stats["loss"] + self.stats["aux"]


def update(state, batch, check):
    model, opt, bridge, stream = state
    u = WeightedUpdate(model, opt, bridge, stream, batch, (-w.MU / w.STD).cuda(), check)
    u.chunk = w.CHUNK
    if check:
        before = [p.detach().clone() for p in model.visual.parameters()]
    row = u.run()
    if check:
        changed = sum(not torch.equal(q, p) for q, p in
                      zip(before, model.visual.parameters(), strict=True))
        assert changed == 197
        row["changed_visual"] = changed
    row["adapter_grad"] = row.pop("encoder_grad")
    assert abs(row["sadl"] - bridge.bridge_weight * row["sadl_raw"]) < 1e-6
    assert abs(row["loss"] - row["pred"] - .015*row["sig"] - row["action_loss"]
               - row["aux"] - row["sadl"]) < 1e-5
    return row


def initial(state):
    model, opt, _, gen = state
    assert not opt.state
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    groups = opt.state_dict()["param_groups"]
    for x in (torch.get_rng_state(), torch.cuda.get_rng_state(), gen.get_state()):
        h.update(x.numpy().tobytes())
    h.update(json.dumps(groups, sort_keys=True).encode())
    return h.hexdigest()


@contextmanager
def trial(arm, label, root=ROOT):
    weight = float(label)
    make = w.make
    out = run_dir(root, arm, label)
    source = w.read(run_dir(root, arm, "0.01") / "world.json")
    assert source["spec"]["sadl"] == .01 and source["spec"]["seed"] == SEED
    cfg = dict(source["spec"], sadl=weight, sweep_sha=w.sha(__file__), io_sha=w.sha(io.__file__))
    peer = run_dir(root, arm, "0.03" if label == "0.10" else "0.10") / "init.json"

    def build(seed):
        assert seed == SEED
        state = make(seed)
        assert state[2].bridge_weight == .01 and state[2].output_weight == .015
        state[2].bridge_weight = weight
        stamp = dict(seed=seed, arm=arm, fingerprint=initial(state))
        for receipt in (out / "init.json", peer):
            if receipt.exists():
                assert w.read(receipt) == stamp, "Initialization or RNG mismatch"
        w.atomic(out / "init.json", stamp)
        return state

    with base.experiment(arm, out.parents[2]) as policy, patch.object(w, "update", update), \
            patch.object(w, "make", build), fast.schedule(policy):
        assert w.ROOT / "runs" / str(SEED) == out
        assert w.config(SEED) == source["spec"], "Base trainer/config drift"
        original_restore, step = w.restore, w.update
        cursor = 0

        def restore(folder, state, spec):
            nonlocal cursor
            assert spec == cfg and folder == out
            if (folder/"world-last.pt").exists():
                header = torch.load(folder/"world-last.pt", mmap=True, weights_only=True,
                                    map_location="cpu")
                assert header["spec"] == cfg and header["step"] == len(header["rows"])
                del header
            rows = original_restore(folder, state, spec)
            cursor = len(rows)
            for old, ref in zip(rows, source["rows"]):
                assert all(old[k] == ref[k] for k in ("ids", "anchor", "step", "length"))
            return rows

        def measured(state, batch, check):
            nonlocal cursor
            ref = source["rows"][cursor]
            assert batch.ids.tolist() == ref["ids"] and batch.anchor == ref["anchor"]
            row = step(state, batch, check)
            # The original runner did not log either field before the switch.
            active = ref["step"] >= cfg["visual_switch"]
            expected = cfg["visual_chunk"] if active else cfg["initial_chunk"]
            assert row["visual_chunk"] == expected == ref.get("visual_chunk", cfg["initial_chunk"])
            assert row["fixed_position_ids"] is active is ref.get("fixed_position_ids", False)
            if cursor == 0:
                check_first(row, ref)
            cursor += 1
            return row

        def config(seed):
            assert seed == SEED
            return cfg.copy()

        with patch.object(w, "config", config), patch.object(w, "restore", restore), \
                patch.object(w, "update", measured):
            yield


def main():
    p = argparse.ArgumentParser()
    p.add_argument("slot", type=int, choices=range(4))
    slot = p.parse_args().slot
    assert __debug__ and torch.cuda.device_count() == 1
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    arm, label = PLAN[slot]
    assert gate(ROOT, weights=True)
    out = run_dir(ROOT, arm, label)
    out.mkdir(parents=True, exist_ok=True)
    if not (out/"world-done.json").exists():
        if not (out/"world-last.pt").exists():
            assert not (out/"world.json").exists() and not list(out.glob("val-*.json"))
        print("Screen", arm, label, SEED, flush=True)
        with trial(arm, label), io.pipeline():
            w.train(0)
    assert verify_trial(ROOT, arm, label, weights=True)
    print("World-only screen finished", arm, label, flush=True)


if __name__ == "__main__":
    main()
