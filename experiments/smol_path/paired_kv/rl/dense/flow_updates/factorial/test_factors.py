"""CPU assertions independent of simulator or training directories."""


def check():
    import numpy as np
    import torch
    import fit, replay, rl_policy as rl
    from factors import prefix_only, install, discard
    from factor_protocol import CELLS, small_keys
    from vision_data import past_indices

    a = torch.arange(4 * 70 * 2).view(4, 70, 2)
    lens = torch.tensor([5, 11, 16, 70])
    t, m = prefix_only(replay.windows, a, lens, 8)
    assert m.sum(1).tolist() == [0, 3, 8, 8]
    changed = a.clone()
    changed[:, 16:] += 99999
    for b, c in zip((t, m), prefix_only(replay.windows, changed, lens, 8), strict=True):
        assert torch.equal(b, c)
    assert torch.equal(t[1, 2:], a[1, 10].expand(48, 2))
    assert torch.equal(t[-1, 7:], a[-1, 15].expand(43, 2))
    assert len(small_keys()) == 26
    before = fit.apply_record, rl.Learner, replay.windows
    for cell, (_, horizon) in CELLS.items():
        with install(fit, cell, object()):
            assert fit.apply_record != before[0] and rl.Learner != before[1]
            assert int(replay.windows(a, lens, 8)[1][-1].sum()) == horizon
        assert (fit.apply_record, rl.Learner, replay.windows) == before
    x = torch.nn.Parameter(torch.tensor(1.0))
    y = torch.nn.Parameter(torch.tensor(1.0))
    handle = x.register_post_accumulate_grad_hook(discard)
    ((x + y) ** 2).backward()
    assert x.grad is None and y.grad == 4
    handle.remove()
    frame = np.r_[np.arange(13), np.arange(19)]
    ix = np.arange(len(frame))
    depth, r, c, past = past_indices(ix, frame)
    for i in ix:
        assert past[c == i].tolist() == list(range(i - frame[i] + frame[i] % 5, i, 5))
        assert r[c == i].tolist() == list(range(depth[i]))


if __name__ == "__main__":
    check()
