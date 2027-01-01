"""Two orthogonal changes to the pinned success replay code. One rank owns one fit."""

from contextlib import contextmanager

import torch

import improve
import replay
import rl_policy as rl
from factor_protocol import options, small_keys, check_layout


def prefix_only(original, actions, lengths, start):
    """Clamp the trailing target and exclude it from both numerator and denominator."""
    target, valid = original(actions, lengths, start)
    assert target.shape == (len(actions), 50, 2) and valid.shape == target.shape[:2]
    ids = torch.arange(50, device=actions.device)
    valid = valid & (ids < 8)
    # Preserve the original within-episode endpoint padding for short final decisions.
    return target.index_select(1, ids.clamp_max(7)), valid


def discard(param):
    param.grad = None


@contextmanager
def install(fit, cell, demos):
    """Use the B learner, its full checkpoint layout and its two fixed CFM passes."""
    frozen, steps = options(cell)
    assert demos is not None and rl.EXEC == 8 and rl.CHUNK == 50
    assert improve.replay is replay and fit.rl is rl
    with improve.install(fit, "B", demos):
        base, update = rl.Learner, fit.apply_record
        original_windows, write = replay.windows, improve.save_once

        class FactorLearner(base):
            def __init__(self, actor, method, seed):
                super().__init__(actor, method, seed)
                check_layout(self.params)
                assert len(self.opt.param_groups) == 1 and self.value is None
                small = small_keys()
                # Keep all masters so rl_state.read/restore hash exactly the deployed policy.
                self.locked = {k: p for k, p in self.params.items() if frozen and k not in small}
                if frozen:
                    for k in self.locked:
                        self.master[k].requires_grad_(False)
                    self.opt.param_groups[0]["params"] = [
                        p for k, p in self.master.items() if k not in self.locked
                    ]
                self.check_frozen()

            def check_frozen(self):
                assert len(self.opt.param_groups[0]["params"]) == (26 if frozen else 155)
                if self.locked:
                    assert all(
                        p.grad is None and self.master[k].grad is None
                        for k, p in self.locked.items()
                    )
                    assert all(self.master[k] not in self.opt.state for k in self.locked)
                    with torch.no_grad():
                        ok = torch.stack(
                            [(self.master[k] == p.float()).all() for k, p in self.locked.items()]
                        )
                        assert bool(ok.all()), "Frozen policy and master must agree"

            def optimize(self):
                if not frozen:
                    return super().optimize()
                self.check_frozen()
                params, master = self.params, self.master
                try:
                    self.params = {k: p for k, p in params.items() if k not in self.locked}
                    self.master = {k: master[k] for k in self.params}
                    return super().optimize()
                finally:
                    self.params, self.master = params, master
                    self.check_frozen()

        def record(*args, **kwargs):
            assert kwargs["cell"] == "B"
            return write(*args, **kwargs, factor=cell, replay_limit=steps, freeze_body=frozen)

        def apply(learner, *args, **kwargs):
            assert isinstance(learner, FactorLearner)
            # Keep the exact same forward/backward graph on every arm. Changing
            # requires_grad can select different BF16 kernels. A locked leaf has
            # no optimizer slot, no clipping contribution and no retained gradient.
            assert all(p.requires_grad for p in learner.params.values())
            hooks = [p.register_post_accumulate_grad_hook(discard) for p in learner.locked.values()]
            try:
                stats = update(learner, *args, **kwargs)
                learner.check_frozen()
                return dict(
                    stats,
                    factor=cell,
                    replay_limit=steps,
                    freeze_body=frozen,
                    optimizer_tensors=len(learner.opt.state),
                )
            finally:
                for hook in hooks:
                    hook.remove()

        try:
            if steps == 8:
                replay.windows = lambda a, n, t: prefix_only(original_windows, a, n, t)
            improve.save_once = record
            fit.apply_record, rl.Learner = apply, FactorLearner
            yield
        finally:
            replay.windows, improve.save_once = original_windows, write
            fit.apply_record, rl.Learner = update, base
