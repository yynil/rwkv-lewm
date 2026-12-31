"""History control. Use the current observation and an empty recurrent state at every decision."""
import fcntl
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib

import numpy as np
from run_paths import archive, checksum, collect, read


class EmptyHistory:
    # collect() skips inter-decision encodes, since the probe discards the prior state.
    world = False
    visual = True

    def __init__(self, runner):
        self.engine = runner
        self.front, self.actor = runner.front, runner.actor
        self.empty_w, self.empty_v = runner.empty_w, runner.empty_v

    def select(self, arm):
        assert arm == "reset"
        self.engine.select("full")

    def plan(self, v, unused, p, eps):
        z = self.actor.world.encode(v)[1]
        w = self.actor.query(z, None)
        return self.engine.plan(v, w, p, eps)


def run(base, fresh, bundle):
    import torch
    from models import q
    from path_masks import Runner, init_actor, load_weights, train_rms
    from cadence import base_draws, digest
    code = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in
        ("run_paths.py","path_masks.py","accelerate_eval.py","history.py"))).hexdigest()
    pool=q.Pool(4)
    try:
        with torch.no_grad(), ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as cpu:
            actor=init_actor(fresh,bundle)
            rms=train_rms(fresh)
            engine=None
            pending=[]
            for first,split in [(73000,'new'),(1000,'eval')]:
                banks=list(base_draws(first,actor.pm.device))
                for seed in (1000,2000):
                    key=load_weights(actor,fresh,bundle,seed)
                    reference=read(fresh/f'study2/Hybrid-{seed}/{split}-40000.json')
                    assert reference['sha']==key and reference['step']==40000
                    print("FIT",first,seed,key,flush=True)
                    obs,_=pool.call("reset",np.arange(10)+first)
                    rgb=torch.from_numpy(obs[0]).cuda()
                    pos=torch.as_tensor(obs[1],device="cuda",dtype=torch.float32)
                    if engine is None:
                        engine=EmptyHistory(Runner(actor,rms,rgb,pos,banks[0][0]))
                    else:
                        v=engine.front(rgb)
                        assert torch.equal(v,actor.front(rgb))
                        w=actor.query(actor.world.encode(v)[1],None)
                        engine.engine.probe(v,w,(pos-actor.pm)/actor.ps,banks[0][0])
                    for i,bank in enumerate(banks):
                        if (bundle/'STOP').exists() or (fresh/'STOP').exists():
                            raise RuntimeError("Paused")
                        folder=base/f"{first}-{seed}-{i}-reset"
                        stamp=dict(first=first,seed=seed,weight=key,arm="reset",block=i,code=code,
                                   base_stream=digest(bank.cpu().numpy()),train_rms=rms)
                        if folder.with_suffix('.json').is_file():
                            record=read(folder.with_suffix('.json'))
                            assert all(record[k]==v for k,v in stamp.items())
                            assert checksum(folder.with_suffix('.npz'))==record['archive']
                            continue
                        pending=[j for j in pending if not(j.done() and j.result())]
                        if len(pending)>=3:
                            pending.pop(0).result()
                        args=collect(pool,engine,bank,stamp,reference["blocks"][i])
                        pending.append(cpu.submit(archive,folder,*args))
                        del args
            for j in pending:
                j.result()
            assert len(list(base.glob("*.json")))==40
            print("COMPLETE",flush=True)
    finally:
        pool.close()


if __name__=="__main__":
    bundle=Path(os.environ['W'])
    base=bundle/"history"
    base.mkdir(exist_ok=True)
    with (bundle/"history.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(base,Path(os.environ['F']),bundle)
