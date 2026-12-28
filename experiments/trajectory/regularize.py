"""Maintain SIGReg time semantics and SADL's corresponding zero-signal reference."""

from itertools import groupby
from pair import SIGReg as SIGReg, CanonicalCapacityMatching

SIG = 0.09
SADL = 0.01


class PackedBridge(CanonicalCapacityMatching):
    def __init__(self, sig):
        super().__init__(
            sig,
            output_weight=SIG,
            bridge_weight=SADL,
            ridge=0.001,
            snr=9.0,
            mode="reference_excitation_free_energy",
            demand_alpha=0.5,
        )

    def _collapse_reference(self, values):
        # SIGReg(0_TxBxD) = B * <(1-phi)^2,weights>. Match the same
        # sample-weighted reduction as packed_sig, even when N_t changes.
        sig = self.output_regularizer
        ref = ((1 - sig.phi).square() @ sig.weights) * self.effective_n
        self._output_collapse_reference.copy_(ref.detach())
        return ref

    def evaluate(self, h, z, counts, stream):
        sig = packed_sig(self.output_regularizer, z, counts, stream)
        self.effective_n = sum(n * n for n in counts) / sum(counts)
        info = self(h[:, None, :], z.detach()[None, :, :], output_loss=sig.detach())
        return sig, info


def packed_sig(reg, z, counts, stream):
    # Every valid row contributes. A single direction matrix per update, just
    # like the rectangular T x B x D reference. Coalesce adjacent equal sizes.
    assert z.ndim == 2 and z.shape[0] == sum(counts)
    initial = stream.get_state()
    offset = 0
    terms = []
    for n, group in groupby(counts):
        nt = sum(group)
        stream.set_state(initial)
        terms.append(reg(z[offset : offset + nt].view(-1, n, z.shape[-1]), generator=stream) * nt)
        offset += nt
    return sum(terms) / len(z)
