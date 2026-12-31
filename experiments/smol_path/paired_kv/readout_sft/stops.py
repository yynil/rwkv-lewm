"""Consult the active stop markers, including those of every predecessor."""

from pathlib import Path
import os

from protocol import NAMES

HERE = Path(__file__).resolve().parent
FRESH = HERE.parent
ROOT = FRESH / "readouts1"


def stop():
    parents = [
        FRESH / s
        for s in (
            "kv_v1",
            "study_v1",
            "study_v2",
            "study2",
            "paired_masks_v1",
            "rl1",
            "rl_v1",
            "rl2",
            "rl_v2",
            "rl3",
            "rl_v3",
            "rl4",
            "rl_v4",
            "readout_v1",
            "rl5",
            "rl_v5",
            "rl6",
            "rl_v6",
            "rl4/cadence",
            "rl4/g80",
            "rl4/g50",
            "rl6/B",
            "rl6/C",
            "rl6/D",
        )
    ]
    if os.path.lexists(FRESH.parent / "HOLD"):
        raise RuntimeError("Paused")
    for path in (FRESH, HERE, ROOT, *parents, *(ROOT / n for n in NAMES)):
        if path.is_symlink() or os.path.lexists(path / "STOP"):
            raise RuntimeError("Paused or unsafe path")
