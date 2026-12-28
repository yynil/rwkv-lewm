"""Temporary fixtures also check grouping of successes, progress and plot generation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from protocol import ARMS, SEEDS, put, read
from report_v3 import report
from test_queue import check


def test(home):
    root = home / "runs"
    root.mkdir()
    logs = home / "logs"
    logs.mkdir()
    put(logs / "queue.json", dict(stage="complete"))
    put(logs / "cpu.json", dict(rows={a: dict(parameters=1) for a in ARMS}))
    check(root)
    for a in ARMS:
        for s in SEEDS:
            p = root / a / str(s)
            put(
                p / "sft.json",
                dict(
                    step=20000,
                    rows=[
                        dict(step=i, loss=1.0 / i, grad=1.0, lr=0.0001, steps_s=5, peak_MiB=1)
                        for i in (1, 100, 20000)
                    ],
                ),
            )
            if a in "EF":
                put(
                    p / "rl.json",
                    dict(
                        step=96,
                        rows=[
                            dict(
                                iter=96,
                                total=32,
                                policy_loss=0.1,
                                value_loss=0.1,
                                bc=0.2,
                                kl_sft=0,
                                actor_grad=1,
                                critic_grad=1,
                                clip=0.4,
                                seconds=1,
                                peak_MiB=20,
                            )
                        ],
                    ),
                )
    out = home / "report"
    report(home, out)
    result = read(out / "summary.json")
    assert result["groups"]["E"]["rl_minus_sft"]["mean"] == 9
    assert result["groups"]["F"]["sft_minus_D"]["mean"] == -2
    assert result["groups"]["E"]["rl_minus_sft"]["gained"] == 36
    assert (out / "curves.png").stat().st_size > 4000


if __name__ == "__main__":
    with TemporaryDirectory() as td:
        test(Path(td))
    print("Report checks passed")
