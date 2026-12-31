"""Record disjoint calibration and audit rollouts with the existing 8/50 evaluator."""

from pathlib import Path

from traces import TracePool, save_once

SPLITS = {"fit": 21_000_000, "audit": 21_100_000}


def record_sft(q, actor, seed, sha, split, output, stop):
    import numpy as np
    import torch
    from action_periods import digest
    from study20 import rollout, seed_current

    first = SPLITS[split]
    folder = Path(output) / split / str(seed)
    pool = q.Pool(3)
    try:
        seed_current(first)
        for begin in range(first, first + 100, 10):
            stop()
            path = folder / f"{begin}.npz"
            if path.exists():
                # Advance exactly the same padded 38 draws as the study evaluator.
                with np.load(path) as rec:
                    if (
                        str(rec["parent_sha"]) != sha
                        or int(rec["flow_seed"]) != first
                        or int(rec["sft_seed"]) != seed
                    ):
                        raise ValueError("Unexpected checkpoint in existing traces")
                    np.testing.assert_array_equal(rec["seeds"], np.arange(begin, begin + 10))
                    for k in rec.files:
                        rec[k]  # Force CRC verification on every field.
                    for draw in range(38):
                        noise = torch.normal(mean=0.0, std=1.0, size=(10, 50, 32), device="cuda")
                        if not draw and digest(noise.cpu().numpy()) != str(rec["noise"]):
                            raise ValueError("Flow noise stream mismatch on resume")
                print(split, seed, begin, "retained 10", flush=True)
                continue
            recorder = TracePool(pool)
            item = rollout(recorder, actor, begin, stream="study", first=first)
            for _ in range(item["calls"], 38):
                torch.normal(mean=0.0, std=1.0, size=(10, 50, 32), device="cuda")
            trace = recorder.finish(pixels=True)
            if trace["lengths"].tolist() != [r["steps"] for r in item["rows"]]:
                raise ValueError("Step count mismatch")
            if trace["hit"].tolist() != [r["success"] for r in item["rows"]]:
                raise ValueError("Success mismatch")
            save_once(
                path,
                **trace,
                sft_seed=seed,
                parent_sha=sha,
                flow_seed=first,
                initial=item["start_sha"],
                noise=item["first_noise_sha"],
                first_plan=item["first_plan_sha"],
                interval=8,
                plan=50,
                horizon=300,
                jitter=0.0,
            )
            print(split, seed, begin, "verified", len(trace["hit"]), flush=True)
    finally:
        pool.close()
