"""Keep every training transition, reset state and its adjoint at a fixed context budget."""

import hashlib
from pathlib import Path
from unittest.mock import patch
from functools import partial

import engine
import hybrid_models as h
import intact_models
import torch
from recurrence import Tape
from episodes import CUT

ROOT = Path(__file__).resolve().parent
CAPS = (8, 16)


class BudgetTape(Tape):
    def __init__(self, *args, cap):
        super().__init__(*args)
        assert not self.truncated and cap in CAPS and cap % CUT == 0
        self.cap = cap

    def forward(self, t, sizes):
        assert t % self.cap + len(sizes) <= self.cap
        if t % self.cap == 0:
            assert self.state is None
        super().forward(t, sizes)
        if (t + len(sizes)) % self.cap == 0:
            y, _, old, i, j = self.history[-1]
            # Reverse must never consume gradients from the following reset span.
            self.history[-1] = (y, None, old, i, j)
            self.state = None


def previous(values, sizes, first, cut=False, *, cap):
    assert not cut
    parts = values.split(sizes)
    return torch.cat(
        [first.expand(n, -1) if t % cap == 0 else parts[t - 1][:n] for t, n in enumerate(sizes)]
    )


def code():
    # Upstream and the extension are checked separately. The native SM86/89 builds differ.
    return {
        x.name: hashlib.sha256(x.read_bytes()).hexdigest()
        for x in [
            ROOT / "length_models.py",
            ROOT / "worker.py",
            ROOT / "env.sh",
            ROOT / "accept_length.py",
        ]
    }


class Three(h.Three):
    def __init__(self, d, device, cap):
        assert cap in CAPS
        super().__init__(d, device)
        self.cap = cap
        self.spec.update(
            history=cap,
            reset_every=cap,
            loss_labels="original INTACT horizon 5; pre-action history reset at cap",
            length_code=code(),
            gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu",
        )

    def step(self, raw, check=False, initial=False):
        # Only within this worker process. All batch layout, regularization, actor labels and optimization stay identical.
        with (
            patch.object(engine, "Tape", partial(BudgetTape, cap=self.cap)),
            patch.object(intact_models, "previous", partial(previous, cap=self.cap)),
        ):
            return super().step(raw, check, initial)
