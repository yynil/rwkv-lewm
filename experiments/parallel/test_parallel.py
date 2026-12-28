"""CPU fixtures for split coverage, atomic publication and rejection paths."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import available
import collect as c
from controllers import FIRST_REMOTE


def test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run = root / "run"
        run.mkdir()
        with patch.multiple(c, RESULT=root, RUN=run):

            def publish(epoch, stage):
                assert epoch == 10
                c.save(stage / "paired.json", [1])
                return {"verified": True}

            def race(epoch, stage):
                (run / "other").mkdir()
                return {}

            assert c.install("test", publish)
            assert not c.install("test", publish)
            assert not c.install("other", race)
            assert c.read(run / "test/paired.json") == [1] and not list((run / "other").iterdir())
        proof = root / "accepted.json"
        (root / "results").mkdir()
        c.save(root / "results/cuda-16.json", {"replay": "match"})
        with patch.multiple(available, OK=proof, LENGTH=root):
            assert not available.available()
            c.save(proof, {"replay": "wrong", "source": available.source()})
            assert not available.available()
            c.save(proof, {"replay": "match", "source": available.source()})
            with patch.object(available, "query", side_effect=["4090,23500,0", ""] * 3):
                assert available.available()
            with patch.object(
                available, "query", side_effect=["4090,23500,0", "", "4090,23000,0", "41"]
            ):
                assert not available.available()
        bank = root / "bank"
        bank.mkdir()
        tasks = [dict(index=i, family=i // 3) for i in range(111)]
        c.save(bank / "tasks.json", tasks)
        (bank / "ranking.npz").write_bytes(b"fixture")
        src = root / "controllers-10"
        src.mkdir()
        weights = {a: a for a in "ABC"}
        for i in range(4):
            c.save(src / f"done-{i}.json", dict(index=i, epoch=10, weights=weights))
        for j in range(FIRST_REMOTE, 111, 4):
            i = j // 4 % 4
            for kind in ("cem", "direct", "shifted_direct"):
                for a in "ABC" if kind == "cem" else "BC":
                    spec = dict(
                        epoch=10,
                        arm=a,
                        device=i,
                        kind=kind,
                        offset=j,
                        weights=a,
                        gpu=c.GPU,
                        native="fixture",
                        code=c.digest(c.ROOT / "controllers.py"),
                        cases=c.digest(bank / "tasks.json"),
                        ranking=c.digest(bank / "ranking.npz"),
                    )
                    result = dict(
                        rows=tasks[j : j + 4], noise=["same"] * 10 if kind == "cem" else []
                    )
                    c.save(
                        src / f"{kind}-{a}-carry-{j:03}-{i}.json",
                        dict(spec=spec, result=result, seconds=1),
                    )
        with (
            patch.multiple(c, RUN=run, RESULT=root, BANK=bank),
            patch.object(c, "weights", return_value=weights),
            patch.object(c, "native", return_value="fixture"),
        ):
            assert c.install("controllers", c.verify_control)
            assert len(list((run / "controllers").glob("*-carry-*.json"))) == 140
            assert len(c.read(run / "controllers/cem-C-carry-108.json")["rows"]) == 3
            path = src / "cem-B-carry-108-3.json"
            value = c.read(path)
            value["result"]["noise"][0] = "bad"
            c.save(path, value)
            try:
                c.install("rejected", c.verify_control)
            except AssertionError:
                pass
            else:
                raise AssertionError("accepted a different CEM proposal")
            assert not (run / "rejected").exists()
    print(
        "Parallel assignment, busy device, final partial batch, proposal and atomic publication checks passed"
    )


if __name__ == "__main__":
    assert __debug__
    test()
