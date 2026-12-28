"""Compare adjacent live training periods using the same 64-transition windows."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics as st


def read(path):
    return json.loads(path.read_text())


def telemetry(path):
    points = {i: [] for i in range(4)}
    with path.open() as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            if len(row) == 5:
                ts = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                points[int(row[1])].append((ts, float(row[2]), float(row[3])))
    return points


def timing(folder, step):
    path = folder / f"timing-{step:03}.json"
    t = read(path)
    assert t["step"] == step and t["length"] == 64 and t["frames"] == 8320
    assert t["epoch"] == 1 and t["image_size"] == 256 and "4090" in t["device"]
    if "io_sha" not in t:
        # The legacy trainer writes this sidecar after both fsync calls.
        t["durable_unix"] = path.stat().st_mtime
        t["start_unix"] = t["durable_unix"] - t["total_s"]
    return t


def measure(folder, start, count, points, overlap):
    rows = [timing(folder, i) for i in range(start, start + count)]
    assert all(("io_sha" in t) == overlap for t in rows)
    assert len({t["device_uuid"] for t in rows}) == 1
    first, last = rows[0]["start_unix"], rows[-1]["durable_unix"]
    window = [(ts, u, m) for ts, u, m in points if first <= ts <= last]
    assert window and window[0][0]-first < 3 and last-window[-1][0] < 3
    # nvidia-smi can stall during a device synchronization. Weight samples by
    # elapsed time and expose both the raw mean and the longest sampling gap.
    gaps = [b[0]-a[0] for a, b in zip(window, window[1:])]
    assert min(gaps) > 0
    # Bound the effect of irregular polling. Each observation represents at
    # most one second here, with the uncovered remainder assigned 0 or 100%.
    edges = [first] + [(a[0]+b[0])/2 for a, b in zip(window, window[1:])] + [last]
    spans = [min(b, ts+.5)-max(a, ts-.5)
             for a, b, (ts, _, _) in zip(edges[:-1], edges[1:], window, strict=True)]
    coverage = sum(spans)/(last-first)
    assert coverage >= .8 and max(gaps) < .05*(last-first)
    lower = sum(span*u for span,(_,u,_) in zip(spans,window,strict=True))/(last-first)
    busy = sum((b-a)*u for a, b, (_, u, _) in zip(edges[:-1], edges[1:], window, strict=True))

    if overlap:
        assert all(t["prefetched"] and not t["epoch_end"] for t in rows)
    for a, b in zip(rows, rows[1:]):
        assert abs(a["start_unix"] + a["total_s"] - b["start_unix"]) < 2
    mean = lambda key: st.mean(t[key] for t in rows)
    return dict(first_step=start, n=count, seconds=(last-first)/count,
                frames_s=sum(t["frames"] for t in rows)/(last-first),
                gpu_pct=busy/(last-first), sample_pct=st.mean(u for _, u, _ in window),
                max_gap_s=max(gaps), samples=len(window), coverage=coverage,
                gap_low_pct=lower, gap_high_pct=lower+100*(1-coverage),
                peak_MiB=max(t["peak_MiB"] for t in rows),
                busy_memory_MiB=max(m for _, _, m in window),
                train_s=mean("wall_s"), foreground_s=mean("total_s"),
                load_wait_s=mean("load_wait_s") if overlap else mean("seconds")-mean("wall_s"),
                load_s=mean("load_s") if overlap else mean("seconds")-mean("wall_s"),
                save_s=mean("snapshot_s") if overlap else mean("commit_s"),
                writer_wait_s=mean("writer_wait_s") if overlap else 0.,
                disk_s=mean("write_s") if overlap else None)


def paired(root, points, count):
    result = {}
    for i, arm in enumerate(("full", "hybrid")):
        a, b = [root/arm/"runs"/str(seed) for seed in (1000, 2000)]
        initial = min(int(f.stem.split("-")[1]) for f in a.glob("timing-*.json")
                      if "io_sha" in read(f))
        start = initial + 1
        x, y = [read(path/"world.json")["rows"] for path in (a, b)]
        for j in range(start - 1, start - 1 + count):
            for k in ("ids", "step", "anchor", "epoch", "length", "visual_chunk", "fixed_position_ids"):
                assert x[j][k] == y[j][k]
        old = measure(b, start, count, points[i*2+1], False)
        new = measure(a, start, count, points[i*2], True)
        result[arm] = dict(sync=old, overlap=new, gain_pct=100*(new["frames_s"]/old["frames_s"]-1))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("--count", type=int, default=3)
    data = p.parse_args()
    print(json.dumps(paired(Path.cwd(), telemetry(data.csv), data.count), indent=2))
