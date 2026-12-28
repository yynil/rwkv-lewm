"""Isolated synthetic receipt tests. No simulator starts or training weights."""
from pathlib import Path
import json
import tempfile
import unittest

from receipts import SEEDS, CONDITIONS, digest, ready
from report_full import scores


class TestQueue(unittest.TestCase):
    def test_requires_all_seeds_and_matching_weights(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            self.assertFalse(ready(folder))
            for seed in SEEDS:
                self.assertFalse(ready(folder))
                d = folder / str(seed)
                d.mkdir()
                def save(name, **data):
                    (d / (name + ".json")).write_text(json.dumps(data))
                for tag in ("cal-10", "sft-final", "rl-final"):
                    (d / (tag+".pt")).write_bytes(tag.encode())
                cal = digest(d/"cal-10.pt")
                spec = dict(mode="Full", layout="FFFFFFFF", seed=seed)
                save("world", spec=spec, step=264, rows=[{}]*264)
                save("world-done", config=spec, cal=cal, steps=264)
                for stage, n in (("sft", 20000), ("rl", 96)):
                    save(stage, spec=dict(seed=seed, world=cal), step=n)
                    for cond in CONDITIONS:
                        hits = 65 + seed//1000
                        rows = [dict(seed=1000+i, success=i<hits, steps=300,
                                     coverage=1.0 if i<hits else 0.0) for i in range(100)]
                        save(f"test-{stage}-{cond}", rows=rows, summary=dict(hits=hits, n=100, rate=hits/100))
                for epoch in range(1, 11):
                    for bn in ("raw", "cal"):
                        save(f"val-{epoch:02}-{bn}", epoch=epoch, bn=bn, n=56832)
                save("complete", seed=seed, steps=20000, iters=96, world=cal,
                     parent=digest(d/"sft-final.pt"), final=digest(d/"rl-final.pt"))
            self.assertTrue(ready(folder))
            self.assertEqual(scores(folder)["sft_clean"]["gap_to_external_pp"], -.5)
            (d/"rl-final.pt").write_bytes(b"changed")
            with self.assertRaises(AssertionError):
                ready(folder)
            (d/"test-rl-noise.json").unlink()
            with self.assertRaises(FileNotFoundError):
                ready(folder, weights=False)


if __name__ == "__main__":
    unittest.main()
