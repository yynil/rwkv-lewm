"""Small CPU tests of missing results, mismatched windows and paired scoring."""
import copy
import json
import tempfile
from pathlib import Path
import unittest

from compare256 import check_execution, timings, CONDITIONS, SEEDS, audit, completed, contrast, control, digest, folders, match, speed


class TestComparison(unittest.TestCase):
    def test_unavailable_is_not_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "smol256"
            self.assertFalse(audit(root)[2])
            result = control(folders(root))["sft_clean"]
            self.assertEqual(result["full512"]["success_pct"], {})
            self.assertNotIn("mean_pp", result["full256-full512"])
            self.assertEqual(speed([]), {})

    def test_match_rejects_permutation_or_other_training_config(self):
        left = (dict(layout="FFFFFFFF", seed=1000, lr=5e-5, image_size=256),
                [dict(ids=[1, 2], epoch=1, step=1, batch=1, length=64, anchor=0)])
        right = copy.deepcopy(left)
        right[0]["layout"] = "RRRLRRRL"
        self.assertEqual(match(left, right), 1)
        right[1][0]["ids"].reverse()
        with self.assertRaises(AssertionError):
            match(left, right)
        right[1][0]["ids"].reverse()
        right[0]["lr"] *= 2
        with self.assertRaises(AssertionError):
            match(left, right)

    def test_complete_requires_both_stages_and_matching_weights(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            def save(name, **v):
                (d / f"{name}.json").write_text(json.dumps(v))
            for tag in ("cal-10", "sft-final", "rl-final"):
                (d / f"{tag}.pt").write_bytes(tag.encode())
            cfg = dict(seed=1000)
            spec = dict(seed=1000, world=digest(d/"cal-10.pt"), batch=32, steps=20000,
                        execute=5, predict=8, visual_parameters=86433024)
            save("world-done", config=cfg, steps=264, cal=spec["world"])
            save("world", step=264)
            save("sft", spec=spec, step=20000)
            spec.update(parent=digest(d/"sft-final.pt"), iters=96)
            save("rl", spec=spec, step=96)
            save("complete", **spec, final=digest(d/"rl-final.pt"))
            for epoch in range(1,11):
                for bn in ("raw","cal"):
                    save(f"val-{epoch:02}-{bn}", epoch=epoch, bn=bn, n=56832)
            rows = [dict(seed=i, coverage=0., success=False, steps=300) for i in range(1000,1100)]
            for stage in ("sft","rl"):
                for cond in CONDITIONS:
                    save(f"test-{stage}-{cond}", rows=rows, summary=dict(n=100, hits=0, rate=0.))
            self.assertTrue(completed(d, cfg, True))
            (d / "rl-final.pt").write_bytes(b"invalid")
            with self.assertRaises(AssertionError):
                completed(d, cfg, True)
            (d / "test-sft-shadow.json").unlink()
            with self.assertRaises(FileNotFoundError):
                completed(d, cfg, False)

    def test_chunk_change_is_audited_and_excluded_from_steady_timing(self):
        cfg = dict(seed=1000, layout="FFFFFFFF", image_size=256, initial_chunk=16,
                   visual_switch=10, visual_chunk=64, fixed_position_ids=True,
                   execution_sha=digest(Path(__file__).with_name("fast256.py")))
        rows = [dict(step=i, batch=i, epoch=1, length=64, seconds=20., wall_s=18.,
                     peak_MiB=8000., visual_chunk=64 if i>=10 else 16,
                     fixed_position_ids=i>=10, changed_visual=197, target_grad=.001)
                for i in range(1, 12)]
        check_execution(cfg, rows)
        with tempfile.TemporaryDirectory() as td:
            for r in rows:
                t = dict(r, layout=cfg["layout"], seed=1000, image_size=256, device="RTX 4090",
                         commit_s=2., total_s=22.)
                (Path(td)/f"timing-{r['step']:03}.json").write_text(json.dumps(t))
            result = timings(Path(td), cfg, rows)
            self.assertEqual([r["chunk"] for r in result], [16]*8+[64])
        for bad in (dict(visual_chunk=16), dict(fixed_position_ids=False),
                    dict(changed_visual=196), dict(target_grad=0.)):
            invalid = copy.deepcopy(rows)
            invalid[9].update(bad)
            with self.assertRaises(AssertionError):
                check_execution(cfg, invalid)

    def test_paired_results(self):
        a = {s: [True] * 55 + [False] * 45 for s in SEEDS}
        b = {s: [False] * 10 + [True] * 50 + [False] * 40 for s in SEEDS}
        scores = contrast(a, b)
        self.assertEqual(scores["pairs"][1000], dict(wins=10, losses=5, delta_pp=5))
        self.assertEqual((scores["mean_pp"], scores["sd_pp"]), (5, 0))
        b.pop(2000)
        self.assertNotIn("mean_pp", contrast(a, b))


if __name__ == "__main__":
    unittest.main()
