"""Re-run LeRobot under classic Pygame to isolate RGB rasterization differences.

Run in a separate environment with pygame==2.6.1 in place of pygame-ce.
Compare against a normal LeRobot run, and the original Gym results, by seed.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import PackageNotFoundError, version
from multiprocessing import get_context
from pathlib import Path

import cv2

from evaluate import PANELS, save_new
from pure_pixels import FROZEN
from run_lerobot import evaluate_shard, sha


def compare(rows, reference):
    assert [x["seed"] for x in rows] == [x["seed"] for x in reference]
    return {
        k: sum(x[k] == y[k] for x, y in zip(rows, reference, strict=True))
        for k in ("success", "steps", "actions_sha256")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym", required=True, type=Path, help="Original evaluate.py directory")
    parser.add_argument(
        "--lerobot", required=True, type=Path, help="Default run_lerobot.py directory"
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert __debug__ and not args.out.exists()
    assert version("pygame") == "2.6.1"
    try:
        version("pygame-ce")
    except PackageNotFoundError:
        pass
    else:
        raise RuntimeError("Install only one pygame provider")
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for panel in ("fixed", "reserved", "fresh"):
            old = json.loads((args.gym / (panel + ".json")).read_bytes())
            primary = json.loads((args.lerobot / (panel + ".json")).read_bytes())
            assert old["controller_sha256"] == primary["source_sha256"]["expert.py"] == FROZEN
            assert not primary["align_rails"] and old["versions"]["pygame"] == "2.6.1"
            assert primary["versions"]["pygame-ce"] == "2.5.8"
            for name, wanted in primary["versions"].items():
                if name == "pygame-ce":
                    continue
                if name == "python":
                    import platform

                    actual = platform.python_version()
                elif name == "opencv":
                    actual = cv2.__version__
                else:
                    actual = version(name)
                assert actual == wanted, (name, actual, wanted)
            for file, checksum in primary["source_sha256"].items():
                assert sha(Path(__file__).parent / file) == checksum
            first, count = PANELS[panel]
            tasks = [(seed, 50, 10, False, None) for seed in range(first, first + count, 50)]
            rows = [row for batch, _ in pool.map(evaluate_shard, tasks) for row in batch]
            assert len(rows) == count
            report = dict(
                n=count,
                wins=sum(x["success"] for x in rows),
                identical_to_gym_classic=compare(rows, old["rows"]),
                identical_to_lerobot_ce=compare(rows, primary["rows"]),
                same_rgb_as_ce=sum(
                    x["rgb_sha256"] == y["rgb_sha256"]
                    for x, y in zip(rows, primary["rows"], strict=True)
                ),
            )
            results[panel] = report
            print(panel, report, flush=True)
    save_new(args.out, dict(pygame=version("pygame"), controller_sha256=FROZEN, panels=results))


if __name__ == "__main__":
    main()
