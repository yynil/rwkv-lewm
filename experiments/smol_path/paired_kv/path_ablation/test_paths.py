"""CPU checks for pairing, provenance failures and masked readouts."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from path_masks import Routing
from path_stats import paired_delta
from run_paths import read
from verify_paths import prefix, verify_file


class Readout:
    def layer(self, x, scale, field, depth):
        return x + scale*field[depth]


class Controls(unittest.TestCase):
    def test_route_uses_real_world_at_visual_slots_without_norm_leak(self):
        with patch("path_masks.torch.ones", return_value=torch.tensor(True)):
            route = Routing(Readout(), 5.)
        x = (torch.arange(2*113*3).reshape(2,113,3) + 1).float()
        scale = x.square().mean(-1,keepdim=True).sqrt()
        w = torch.randn(16,2,113,3)
        for depth in (0, 7, 15):
            route.direct.fill_(True)
            full = route.layer(x,scale,w,depth)
            self.assertTrue(torch.equal(full, Readout().layer(x,scale,w,depth)))
            self.assertTrue(torch.equal(route.layer(x,scale,w*0,depth),x))
            route.direct.fill_(False)
            test = route.layer(x,scale,w,depth)
            self.assertTrue(torch.equal(test[:,:64], 5*w[depth,:,:64]))
            self.assertTrue(torch.equal(test[:,64:],full[:,64:]))
            changed = x.clone()
            changed[:,:64] *= 20
            self.assertTrue(torch.equal(test,route.layer(
                changed,changed.square().mean(-1, keepdim=True).sqrt(),w,depth)))
            off = route.layer(x,scale,w*0,depth)
            self.assertFalse(off[:,:64].count_nonzero())
            self.assertTrue(torch.equal(off[:,64:],x[:,64:]))

    def test_paired_bootstrap_uses_scene_clusters_and_strata(self):
        a = np.array([[1., -1., 1.], [-1., 1., -1.]])
        self.assertEqual(paired_delta([a]), (0., 0., 0.))
        self.assertEqual(paired_delta([a, np.ones((2,3))]), (50., 50., 50.))
        self.assertEqual(paired_delta([a-1]), (-100., -100., -100.))

    @unittest.skipUnless(os.getenv("W") and os.getenv("F"), "Private run unavailable")
    def test_reject_inconsistent_receipt(self):
        src = prefix(Path(os.environ["W"]),73000,1000,0,"full")
        ref = read(Path(os.environ["F"])/"study2/Hybrid-1000/new-40000.json")
        stamp = read(src.with_suffix(".json"))
        with tempfile.TemporaryDirectory() as folder:
            dst = Path(folder)/"copy"
            dst.with_suffix(".npz").write_bytes(src.with_suffix(".npz").read_bytes())
            for key, val in (("stats",{}),("code","bad"),("first_noise_sha","bad"),
                             ("weight","bad"),("archive","bad"),("arm","reset")):
                dst.with_suffix(".json").write_text(json.dumps({**stamp,key:val}))
                with self.assertRaises(AssertionError):
                    verify_file(dst,ref,73000,1000,0,"full")
            dst.with_suffix(".json").write_text(json.dumps(stamp))
            verify_file(dst,ref,73000,1000,0,"full")


if __name__ == "__main__":
    unittest.main()
