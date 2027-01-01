"""Prespecified E and F comparisons to the same A initialization and panels."""

from protocol import sha, START_SHA, FIXED, RESERVED, SEEDS, expected_spec, read, validate_streams

SFT = "6f429357f62cab1faf6ef0c3991c3f3d8568dddaa9a0e9506fccdc511532c418"
TOWER = 86_433_024
TOWER_SHA = "d9ad1e83602bb52cfea76cc5fae35b9762f35fd2f32f2d8e1584ca88d8d1b515"
INITIAL = {
    "E": "e05bdc5a3ea8d29fa74267134a612d181a808372abcad68318f0c9052f0cdddb",
    "F": "55ad0f480958c08d1415aca8df587e0ef7b7240e2bb8da327f99ea4cf30df4c4",
}
PARAMETERS = {"E": 186350880, "F": 271478862}
TENSORS = {"E": 353, "F": 656}
JOBS = tuple((a, s) for s in SEEDS for a in ("E", "F"))


def spec_for(base, code, arm):
    assert base["initial"] == START_SHA and base["arm"] == "A" and base["frozen_vision"]
    return dict(
        base,
        code=code,
        control_code=SFT,
        arm=arm,
        reference_arm="A",
        frozen_vision=False,
        frozen_world=arm == "E",
        frozen_connector=arm == "E",
        frozen_prefix=arm == "E",
        initial=INITIAL[arm],
        initial_tower=TOWER_SHA,
        trainable=PARAMETERS[arm],
        tensors=TENSORS[arm],
        vision_parameters=TOWER,
        source="live_rgb",
        history="causal_five_phase_full_prefix",
        world_stop_gradient=arm == "E",
        bn_running_stats="fixed",
        history_chunk=24,
        objective="masked_demo_flow_matching",
        prefix_readout="A",
    )


def spec_at(fresh, code, arm, seed):
    base = expected_spec(fresh, SFT, "A", seed)
    assert read(fresh / "readouts1" / f"A-{seed}" / "spec.json") == base
    return spec_for(base, code, arm)


def verify_curves(rows, reference, arm):
    import math

    validate_streams(rows, reference)
    for r in rows:
        for k in ("vision_grad", "world_grad", "connector_grad", "prefix_grad"):
            assert math.isfinite(r[k]) and r[k] >= 0
            if k != "vision_grad" and arm == "E":
                assert r[k] == 0
            elif r["step"] == 2:
                assert r[k] > 0


def verify(fresh, code, *, final=False, deep=False):
    assert not deep or final
    count = dict(steps=0, episodes=0)
    for arm, s in JOBS:
        d = fresh / "ef1/vision" / f"{arm}-{s}"
        ref = fresh / "readouts1" / f"A-{s}"
        if not (d / "spec.json").exists():
            assert not final
            continue
        distance = read(d / "live.json")
        assert distance["frames"] >= 32 and all(0 <= distance[k] < 0.025 for k in ("grid", "taps"))
        spec = spec_at(fresh, code, arm, s)
        assert read(d / "spec.json") == spec
        rows = read(d / "curve.json") if (d / "curve.json").exists() else []
        anchor = read(ref / "curve.json")
        assert len(anchor) == 850 and anchor[-1]["step"] == 40000
        verify_curves(rows, anchor, arm)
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
                forecast = d / f"forecast-{tag}-{j:05}.json"
                if forecast.is_file():
                    probe = read(forecast)
                    source = fresh / "readouts1/A-1000" / f"{tag}-40000.json"
                    assert probe["meta"] == dict(
                        source=sha(source),
                        step=j,
                        sha=x["sha"],
                        panel=tag,
                        code=code,
                        arm=arm,
                        seed=s,
                    )
                    import math

                    for k in ("H", "Z"):
                        assert all(math.isfinite(v) and v >= 0 for v in probe[k].values())
                    assert set(probe["predictions"]) == {"1", "4", "8", "16"}
                    for k, row in probe["predictions"].items():
                        assert row["count"] == sum(
                            z["steps"] >= 5 * int(k) for z in read(source)["rows"]
                        )
                        assert set(row) == {
                            "count",
                            "persistence",
                            "direct",
                            "direct_shuffled",
                            "recursive",
                            "recursive_shuffled",
                        }
                        assert all(math.isfinite(v) and v >= 0 for v in row.values())
                else:
                    assert not final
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
    for s in SEEDS:
        pair = [fresh / "ef1/vision" / f"{arm}-{s}" for arm in "EF"]
        if all((d / "live.json").exists() for d in pair):
            assert read(pair[0] / "live.json") == read(pair[1] / "live.json")
        if all((d / "restart.json").exists() for d in pair):
            x, y = [read(d / "restart.json") for d in pair]
            assert x["first_loss"] == y["first_loss"] and x["replayed"] and y["replayed"]
    if final:
        assert count == dict(steps=160000, episodes=4000)
    return count
