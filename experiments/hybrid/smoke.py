"""Only tiny CPU fixtures. None of these numbers measure performance."""

import copy
from unittest.mock import patch

import hybrid_eval as ev
import intact_models
import offline
import planning
import torch
from hybrid_models import ARMS, ROOT, Model
from pair import writejson
from push_data import Push


@torch.no_grad()
def main():
    assert not torch.cuda.is_available()
    d = Push()
    tasks = ev.cases(d)[:2]
    results, noise = {}, None
    with patch.object(planning, "gpu", torch.as_tensor):
        u, true = planning.diagnostic(d, tasks, ns=5)
        for a in ARMS:
            m = copy.deepcopy(Model(a, "cpu")).eval()
            assert m.intent_actor.core.dynamics is m.dynamics
            for layer in m.dynamics.layers:
                mod = layer.mod if hasattr(layer, "mod") else layer.adaLN_modulation
                mod[-1].weight.normal_(0, 0.01)
                mod[-1].bias.fill_(0.2)
            x, actions = torch.randn(2, 12, 192), torch.randn(2, 12, 10)
            y, state = m.predict(x, m.action_encoder(actions))
            past, preds = None, []
            for t in range(12):
                q, past = offline.advance(m, "carry", past, x[:, t], actions[:, t])
                preds.append(q)
            torch.testing.assert_close(torch.stack(preds, 1), y, atol=0.002, rtol=0.002)
            if a != "Full":
                assert offline.project_state([s for s in state if len(s) == 3]).shape == (2, 192)
            for mode in ["carry", "slide", "reset"]:
                for c in ["direct", "cem"]:
                    out = ev.control(
                        m, mode, d, tasks, c, 4001, u, true, ns=6, iters=2, elite=2, turns=2
                    )
                    assert len(out["rows"]) == 2
                    if c == "cem":
                        noise = noise or out["noise"]
                        assert noise == out["noise"] and len(noise) == 2
                    results[c + "/" + a + "-" + mode] = out["rows"]
            print(a, "ok")
    pairs = [(c + "/" + a, c + "/" + b) for a, b in ev.contrasts() for c in ("direct", "cem")]
    pairs += [(k, k.replace("cem/", "direct/")) for k in results if k.startswith("cem/")]
    assert len(ev.protocol.paired(results, pairs)) == 27 and len(results) == 18
    with torch.enable_grad():
        h = torch.randn(11, 3, requires_grad=True)
        prev = intact_models.previous(h, (1,) * 11, h.new_zeros(1, 3), False)
        grad = torch.autograd.grad(prev[8].sum(), h)[0]
        assert (grad[7] == 1).all() and grad.count_nonzero() == 3
    writejson(
        ROOT / "results/control_cpu.json",
        dict(arms=ARMS, modes=list(results), noise=noise, pairs=len(pairs)),
    )


if __name__ == "__main__":
    main()
