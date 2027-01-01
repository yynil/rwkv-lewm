"""Two full PushT SFT fits. One history-encoding helper GPU per trainable tower."""

import os, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FRESH = HERE.parent
ROOT = FRESH / "rl7"
sys.path[:0] = [str(HERE), str(FRESH / "readout_v2"), str(FRESH / "rl_v6"), str(FRESH / "rl_v4")]
from run_readouts import build
from vision_spec import spec_for, spec_at, read, RESERVED, START_SHA
from protocol import sha, TAPS
from vision_data import Live, enable
from fit_vision import fit, evaluate, check_state
import torch


def create(fresh, seed, rank, code, helper=None):
    q, tr, actor, _, base, _ = build(fresh, None, "A", seed, rank, code, training=False)
    assert base["initial"] == START_SHA
    net = enable(actor)
    spec = spec_for(
        base, code, tr.digest(tr.saved_state(net)), tr.digest(actor.front.tower.state_dict())
    )
    assert len(net.parameters_for_sft()) == 353
    return q, tr, actor, Live(q, actor, helper), spec


def preflight(q, dataset, seed, fresh):
    from study20 import sample_order

    # Compare the initial live branch to A on the exact first minibatch.
    ids = sample_order(seed, 40000)[0].numpy()
    path = fresh / "kv1/taps.pt"
    assert sha(path) == TAPS
    taps = torch.load(path, weights_only=True, map_location="cpu", mmap=True)["taps"][ids].cuda()
    ref = q.getdemo()[ids].cuda()
    v, w, *_ = dataset.load(ids)

    def rel(a, b):
        return float((a.detach().float() - b.float()).norm() / b.float().norm())

    result = dict(grid=rel(v, ref), taps=rel(w, taps), frames=dataset.n_frames)
    print("Live feature check", seed, result, flush=True)
    assert max(result["grid"], result["taps"]) < 0.025
    assert dataset.aux is None or dataset.checked
    return result


def run():
    from train_factor import stop
    from action_periods import validate_rows
    from factor_protocol import check_previous, STAGES

    stop()
    rank = int(os.environ["LOCAL_RANK"])
    assert (
        int(os.environ["WORLD_SIZE"]) == 4 and rank == int(os.environ["RANK"]) and rank in range(4)
    )
    if rank >= 2:
        return
    seed = (1000, 2000)[rank]
    code = sha(HERE / "pinned.json")
    assert read(ROOT / "predecessor.json") == dict(
        code=code, parent=check_previous(FRESH), audit=True
    )
    assert all(read(ROOT / (s + ".json"))["strict_pairs"] for s in STAGES)
    assert all("4090" in torch.cuda.get_device_name(i) for i in (rank, rank + 2))
    folder = ROOT / "vision" / f"E-{seed}"
    reference = FRESH / "readouts1" / f"A-{seed}"
    q, tr, actor, dataset, spec = create(FRESH, seed, rank, code, torch.device("cuda", rank + 2))
    assert spec == spec_at(FRESH, code, seed, read(HERE / "acceptance.json")["vision"])
    folder.mkdir(exist_ok=True)
    initial = preflight(q, dataset, seed, FRESH)
    f = folder / "live.json"
    if f.exists():
        assert read(f) == initial
    else:
        q.tower.atomic(f, initial)
    stop()
    # Anchor every block to the paired original A policy on its predeclared panel.
    fit(folder, actor.net, dataset, actor, spec, q, tr, stop, validate_rows, FRESH, reference)
    assert read(folder / "complete.json")["spec"] == spec
    results = {}
    for j in RESERVED:
        stop()
        ck = torch.load(
            folder / f"step-{j:05d}.pt", weights_only=True, map_location="cpu", mmap=True
        )
        check_state(ck, spec, tr.digest)
        assert ck["step"] == j and ck["sha"] == read(folder / f"eval-{j:05d}.json")["sha"]
        with torch.no_grad():
            for k, v in actor.net.parameters_for_sft().items():
                v.copy_(ck["model"][k])
        weight = ck["sha"]
        assert tr.digest(tr.saved_state(actor.net)) == weight
        del ck

        def status(phase, step, count):
            q.tower.atomic(
                folder / "test-status.json",
                dict(phase=phase, step=step, checkpoint=40000, evaluated=count, utc=time.time()),
            )

        r = evaluate(
            q,
            actor,
            actor.net,
            folder,
            spec,
            j,
            weight,
            stop,
            status,
            validate_rows,
            held=True,
            reference=reference,
        )
        results[str(j)] = r["metrics"]
        status("verified", j, 100)
    q.tower.atomic(folder / "reserved.json", dict(spec=spec, results=results))


if __name__ == "__main__":
    run()
