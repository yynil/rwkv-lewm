"""PushT Full MHA. Run one phase in a fresh process using the unchanged D trainers."""
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
import training as world
import sequence

ROOT = Path(__file__).resolve().parent
original_config = world.config


def backbone(seed, device="cuda"):
    m = world.cur.hm.Model("Full", device)
    torch.manual_seed(seed)
    m.encoder = world.base.Spatial().to(device)
    assert m.dynamics.layout == "FFFFFFFF" and not m.dynamics.rwkv
    assert all(b.attn.heads == 16 and b.attn.to_qkv.out_features == 3*16*64
               for b in m.dynamics.layers)
    assert m.intent_actor.core.dynamics is m.dynamics
    return m


def config(seed):
    return dict(original_config(seed), mode="Full", layout="FFFFFFFF",
                attention="causal RoPE 16x64", sequence_sha=world.sha(sequence.__file__),
                entry_sha=world.sha(__file__))


@contextmanager
def full_only():
    # The parent is also used by paused Hybrid checkpoints. Keep its code and
    # fingerprints intact. Policy imports its own references to ROOT and config.
    with ExitStack() as stack:
        stack.enter_context(patch.object(world.base, "model", backbone))
        for name, value in (("ROOT", ROOT), ("config", config)):
            stack.enter_context(patch.object(world, name, value))
        yield


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["verify", "world", "test-policy", "policy"])
    parser.add_argument("rank", type=int, choices=range(4))
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    with full_only():
        if args.phase == "verify":
            import test_sequence
            import verify_d
            print("causality and KV", test_sequence.verify(backbone(1000)))
            verify_d.verify()
        elif args.phase == "world":
            world.train(args.rank)
        else:
            import policy_d
            assert policy_d.ROOT == ROOT and policy_d.config is config
            assert policy_d.model is world.model
            if args.phase == "test-policy":
                import test_policy_d
                test_policy_d.check()
            else:
                policy_d.main(args.rank)


if __name__ == "__main__":
    main()
