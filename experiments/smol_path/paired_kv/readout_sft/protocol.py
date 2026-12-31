"""Shared public protocol. No device or model initialization at import time."""

import hashlib
import json
import math
from pathlib import Path

ARMS = ("A", "B", "C", "D")
SEEDS = (1000, 2000)
FIXED = tuple(range(5000, 40001, 5000))
RESERVED = (20000, 40000)
STAGES = ("fit1000", "fit2000", "test1000", "test2000")
NAMES = tuple(f"{a}-{s}" for s in SEEDS for a in ARMS)
PARENT = "2e477e98ebe1f0cf12d1309f76a3ffdc865f31879a40c056bf7836c2744cda86"
INITIAL = "398a1c6f083ae6eb18709a1b889efc928f1b473775e37f9b1204c9fd58020ff6"
Z_SHA = "8796442fb3a8de4a5c6d9f403e838417523c5feea017ee5901a21d8a4cd33b4b"
TAPS = "97495076ad87ef935bf09f95bf4785ed0faafa004d38f54055fe8c23fdcafce2"
RMS = 135.86448669433594
UPSTREAM = "13d29d127c90129f9eb60774db5a9ffa3390a9961839c47f86695d320fa1327b"
STREAM = {
    1000: "6125a3e3d2bfef5a095f8b60c809539a1875b5ae71ddc6e4adfb39fd1cb086b8",
    2000: "22c8c3a620b44a7db3aea1e94af7bda0b13062e27bfeb9a22a9682265e73b512",
}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fd:
        for block in iter(lambda: fd.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def reference_rows(fresh, seed):
    d = fresh / "study2" / f"Hybrid-{seed}"
    rows = read(d / "curve.json")
    assert len(rows) == 850 and rows[-1]["step"] == 40000
    assert rows[-1]["stream"] == STREAM[seed]
    return rows


def validate_streams(rows, expected):
    assert len(rows) <= len(expected)
    for a, b in zip(rows, expected):
        for field in ("step", "count", "lr", "stream"):
            assert a[field] == b[field], (a["step"], field)
        assert all(
            math.isfinite(a[k]) and a[k] >= 0
            for k in ("loss", "grad", "clip", "max_grad", "lr", "seconds", "peak_MiB")
        )
        assert a["seconds"] > 0 and a["peak_MiB"] > 0 and a["clip"] <= 1


def make_spec(base, code, initial, arm, seed):
    assert base["code"] == UPSTREAM and base["model"] == "Hybrid" and base["seed"] == seed
    assert base["frozen_vision"] and base["frozen_world"] and base["initial"] == INITIAL
    assert base["tokens"] == TAPS and arm in ARMS and seed in SEEDS
    assert base["steps"] == 40000 and base["data_frames"] == 25650 and base["demos"] == 206
    assert [base[k] for k in ("batch", "plan", "interval", "flow", "horizon", "eval_batch")] == [
        32,
        50,
        8,
        10,
        300,
        10,
    ]
    assert (base["starts"], base["new_starts"]) == ([1000, 1099], [73000, 73099])
    fields = (
        "arm",
        "cal",
        "weights",
        "data",
        "rgb",
        "manifest",
        "temporal",
        "tokens",
        "base_runtime",
        "precision",
        "transformers",
        "torch",
        "betas",
        "eps",
        "weight_decay",
        "order",
        "starts",
        "new_starts",
        "eval_seed",
        "new_seed",
        "optimizer",
        "clip",
        "floor",
    )
    spec = {("pretrain" if k == "arm" else k): base[k] for k in fields}
    return dict(
        **spec,
        model="Hybrid",
        arm=arm,
        seed=seed,
        initial=initial,
        code=code,
        base_initial=INITIAL,
        first_order=base["parent_order"],
        frozen_vision=True,
        frozen_world=True,
        trainable=99917856,
        adapter="residual192",
        source_z=Z_SHA,
        rms=RMS,
        batch=32,
        data_frames=25650,
        demos=206,
        steps=40000,
        plan=50,
        flow=10,
        interval=8,
        horizon=300,
        eval_batch=10,
        lr=1e-4,
        warmup=1000,
        restart_lr=2e-5,
        restart_warmup=500,
        boundary=20000,
        eval_steps=list(FIXED),
        new_steps=list(RESERVED),
    )


def check_predecessor(fresh):
    root = fresh / "rl5"
    prev = sha(fresh / "rl4/complete.json")
    ref = sha(fresh / "rl3/complete.json")
    assert read(root / "complete.json") == dict(
        strict_pairs=True,
        code=PARENT,
        stages=["clock", "local", "joint"],
        train_episodes=36864,
        archives=1152,
        evaluations=6000,
        reference=prev,
        iterations=96,
    )
    assert read(root / "predecessor.json") == dict(
        previous=prev,
        control=ref,
        code=PARENT,
        all_stages=True,
        control_metrics=sha(root / "control.json"),
    )
    for stage in ("clock", "local", "joint"):
        assert read(root / (stage + ".json")) == dict(
            code=PARENT,
            stage=stage,
            strict_pairs=True,
            prior=prev,
            train_episodes=12288,
            episodes=2000,
        )
    return sha(root / "complete.json")


START_SHA = "f6dc0d24aab048dc46925398907258cac14cc7f9864d9d8f7cdb2ddaa2f9f4ba"
ANCHORS = {
    1000: (
        "e7c07e18e5ba16ccfd3987b676e62f93f68db2fd94055137cccb482a85905f71",
        "77886a1bc16b960cb866039f98b9d036eaddeadb8786b9b305899f7615c22872",
        "e7b28e1d7629ac9adadfc4ef38fc22d5a71a905c6bbaf2f1c3bde2a945006bf5",
        "aaeee56489d9c63c1349939466668b19d0e66821543d0b85f163636d31061fcb",
    ),
    2000: (
        "2be6c698cc3eb41d90fe19e123ae99dddff47176c3627d6f38aa7a2c4abda8a5",
        "5da15faf1cb29253d6fe0a6f725bf7d6055fdcda6a3759899fa1a8a7aedf420b",
        "4810a8181c205fb0942720d4219af674422f5786bcfe9f92049590f00ab63a59",
        "2c36be2e5e3827a121174dea6d7e2c8b19ddd042f512db987e9472343f0ccb53",
    ),
}


def verify_anchors(fresh):
    for s in SEEDS:
        old = fresh / "study2" / f"Hybrid-{s}"
        ref = fresh / "rl4/g95" / f"SFT-{s}"
        paths = (
            old / "spec.json",
            old / "curve.json",
            ref / "eval-40000.json",
            ref / "new-40000.json",
        )
        assert tuple(sha(f) for f in paths) == ANCHORS[s], s


def expected_spec(fresh, code, arm, seed):
    return make_spec(read(fresh / f"study2/Hybrid-{seed}/spec.json"), code, START_SHA, arm, seed)


def stage_receipt(code, stage, parent):
    assert stage in STAGES
    train = stage.startswith("fit")
    return dict(
        stage=stage,
        strict_pairs=True,
        code=code,
        parent=parent,
        updates=160000 if train else 0,
        episodes=3200 if train else 800,
    )


def full_receipt(code, parent):
    return dict(
        strict_pairs=True,
        code=code,
        stages=list(STAGES),
        parent=parent,
        fits=8,
        updates=320000,
        evaluations=8000,
        checkpoints=64,
        blocks=800,
    )
