"""Check an unmodified, eager reference rollout against the captured path."""
import os
from pathlib import Path
import json


def main():
    import torch, numpy as np
    import cadence
    from path_masks import init_actor, load_weights
    from models import q
    import study20
    f=Path(os.environ['F'])
    root=Path(os.environ['W'])
    actor=init_actor(f,root)
    pool=q.Pool(3)
    try:
        for seed in (1000,2000):
            path=root/f'results/73000-{seed}-0-full'
            key=load_weights(actor,f,root,seed)
            ref=json.loads(path.with_suffix(".json").read_text())
            assert key==ref['weight']
            study20.seed_current(73000)
            bank=next(cadence.base_draws(73000,actor.pm.device))
            rows,stamp,trace=cadence.block(pool,actor,73000,bank,False,lambda:None)
            for k in ('start_sha','first_noise_sha','base_stream','first_plan_sha'):
                assert ref[k]==stamp[k],k
            for r, v in zip(rows, ref['rows'], strict=True):
                assert set(r) == set(v)
                for k in r:
                    if k in ("coverage", "final"):
                        np.testing.assert_allclose(r[k], v[k], rtol=0, atol=1e-12)
                    else:
                        assert r[k] == v[k], (k, r, v)
            with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
                for k in trace:
                    if k == "state":
                        cols = np.arange(trace[k].shape[1]) != 8
                        np.testing.assert_array_equal(z[k][:,cols], trace[k][:,cols])
                        np.testing.assert_allclose(z[k][:,8], trace[k][:,8], rtol=0, atol=1e-12)
                    elif k == "coverage":
                        np.testing.assert_allclose(z[k], trace[k], rtol=0, atol=1e-12)
                    else:
                        np.testing.assert_array_equal(z[k], trace[k])
                err = max(np.max(abs(z["coverage"]-trace["coverage"])),
                          np.max(abs(z["state"][:,8]-trace["state"][:,8])))
            print('Exact native actions and pixels',seed,len(rows),int(trace['lengths'].sum()),
                  'max coverage difference',float(err),flush=True)
    finally:
        pool.close()


if __name__=='__main__':
    main()
