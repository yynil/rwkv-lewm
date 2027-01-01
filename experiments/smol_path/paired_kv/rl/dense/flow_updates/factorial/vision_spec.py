"""One prespecified visual fine-tuning contrast to readout A."""

from protocol import START_SHA, FIXED, RESERVED, SEEDS, expected_spec, read, validate_streams
from factor_protocol import SFT

TOWER = 86_433_024
PARAMETERS = 99_917_856 + TOWER
TENSORS = 353


def spec_for(base, code, initial, tower):
    assert base["initial"] == START_SHA and base["arm"] == "A" and base["frozen_vision"]
    return dict(
        base,
        code=code,
        control_code=SFT,
        arm="E",
        frozen_vision=False,
        reference_arm="A",
        frozen_connector=True,
        initial=initial,
        initial_tower=tower,
        trainable=PARAMETERS,
        vision_parameters=TOWER,
        source="live_rgb",
        history="current_weights_five_phase",
        world_stop_gradient=True,
    )


def spec_at(fresh, code, seed, receipts):
    base = expected_spec(fresh, SFT, "A", seed)
    assert read(fresh / "readouts1" / f"A-{seed}" / "spec.json") == base
    return spec_for(base, code, receipts["initial"], receipts["tower"])


def verify_curves(rows, reference):
    import math

    validate_streams(rows, reference)
    for r in rows:
        assert math.isfinite(r["vision_grad"]) and r["vision_grad"] > 0


def verify(fresh, code, receipts, *, final=False, deep=False):
    assert not deep or final
    count = dict(steps=0, episodes=0)
    for s in SEEDS:
        d = fresh / "rl7/vision" / f"E-{s}"
        ref = fresh / "readouts1" / f"A-{s}"
        if not (d / "spec.json").exists():
            assert not final
            continue
        distance = read(d / "live.json")
        assert distance["frames"] >= 32 and all(0 <= distance[k] < 0.025 for k in ("grid", "taps"))
        spec = spec_at(fresh, code, s, receipts)
        assert read(d / "spec.json") == spec
        rows = read(d / "curve.json") if (d / "curve.json").exists() else []
        anchor = read(ref / "curve.json")
        assert len(anchor) == 850 and anchor[-1]["step"] == 40000
        verify_curves(rows, anchor)
        n = rows[-1]["step"] if rows else 0
        count["steps"] += n
        scores, held = {}, {}
        for tag, points in (("eval", FIXED), ("new", RESERVED)):
            for j in points:
                name = f"{tag}-{j:05}.json"
                if not (d / name).is_file():
                    assert not final
                    continue
                from checks import agree, verify_report

                x, y = read(d / name), read(ref / name)
                assert x["spec"] == spec and j <= n
                verify_report(x, j, tag, False)
                verify_report(y, j, tag, False)
                agree(x, y)
                if tag == "eval":
                    scores[str(j)] = x["summary"]
                else:
                    assert x["sha"] == read(d / f"eval-{j:05}.json")["sha"]
                    held[str(j)] = x["metrics"]
                if deep:
                    import cadence, torch, paired_train as tr
                    from fit_vision import check_state

                    first = 1000 if tag == "eval" else 73000
                    cadence.verify_eval(x, d, spec, j, x["sha"], first, False, deep=True)
                    for i, b in enumerate(x["blocks"]):
                        assert read(d / "blocks" / f"{first}-{j:05}-{i}.json") == dict(
                            weight=x["sha"],
                            adaptive=False,
                            spec=spec,
                            stamp=b,
                            rows=x["rows"][10 * i : 10 * i + 10],
                        )
                    if tag == "eval":
                        ck = torch.load(
                            d / f"step-{j:05}.pt", weights_only=True, map_location="cpu", mmap=True
                        )
                        check_state(ck, spec, tr.digest)
                        assert ck["sha"] == x["sha"] and ck["step"] == j
                        assert ck["rows"] == rows[: len(ck["rows"])]
                        del ck
                count["episodes"] += 100
        if final:
            assert n == 40000 and len(rows) == 850
            assert read(d / "restart.json")["replayed"]
            assert read(d / "complete.json") == dict(
                step=n,
                stream=anchor[-1]["stream"],
                sha=read(d / "eval-40000.json")["sha"],
                spec=spec,
                scores=scores,
            )
            assert read(d / "reserved.json") == dict(spec=spec, results=held)
        if deep:
            assert (d / "last.pt").samefile(d / "step-40000.pt") and not list(d.glob("*.pending"))
            assert len(list((d / "blocks").glob("*.npz"))) == 100
            assert len(list((d / "blocks").glob("*.json"))) == 100
    if final:
        assert count == dict(steps=80000, episodes=2000)
    return count
