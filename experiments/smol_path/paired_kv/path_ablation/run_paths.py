"""PushT 40k paired path ablation. Inference only. Archive ten scenes at a time."""
import os
import time
import json
import fcntl
import hashlib
import multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(path, record):
    # Never replace an earlier receipt, even after a restart.
    tmp = path.with_suffix(f".{os.getpid()}.part")
    with tmp.open("xb") as handle:
        handle.write(json.dumps(record, allow_nan=False, indent=1).encode())
        handle.flush()
        os.fsync(handle)
    assert read(tmp) == record
    os.link(tmp, path)
    tmp.unlink()


def archive(folder, env, stamp, first_plan):
    from traces import save_once
    from cadence import decode
    from timing import summary
    trace = env.finish(pixels=True)
    when = np.arange(300)[None, :] < trace['lengths'][:, None]
    when &= np.arange(300)[None, :] % 8 == 0
    rows = decode(trace, when)
    stats = summary(rows)
    path = folder.with_suffix(".npz")
    save_once(path, **trace, replans=when, first_plan=first_plan,
              **{k: stamp[k] for k in ('weight','arm','seed','first','block','base_stream','code')})
    publish(folder.with_suffix(".json"), dict(**stamp, archive=checksum(path), rows=rows, stats=stats))
    print("SAVED", folder.name, stats["successes"], stats["reach90"], round(stats['peak'],4),
          round(stamp['elapsed'],2), flush=True)
    return folder.name


def collect(pool, engine, bank, stamp, ref):
    import torch
    from action_periods import digest
    from traces import TracePool
    actor = engine.actor
    begin = stamp['first'] + stamp['block']*10
    device = actor.pm.device
    start = time.monotonic()
    env = TracePool(pool)
    obs, _ = env.call('reset', np.arange(10)+begin)
    stamp['start_sha'] = digest(obs[0], obs[1])
    stamp['first_noise_sha'] = digest(bank[0].cpu().numpy())
    assert stamp['start_sha'] == ref['start_sha'] and stamp['first_noise_sha'] == ref['first_noise_sha']
    actor.reset(10, False, 87005 + begin - 1000)
    engine.select(stamp['arm'])
    past, states, offsets = [None]*5, [None]*5, []
    alive = np.ones(10, bool)
    for t in range(300):
        decision = (t % 8 == 0)
        if engine.world or (engine.visual and decision):
            v = engine.front(torch.from_numpy(obs[0]))
        else:
            v = engine.empty_v
        if engine.world:
            phase = t % 5
            z = actor.world.encode(v)[1]
            if t >= 5:
                delta = torch.as_tensor(np.stack(offsets,1), device=device, dtype=torch.float32)
                _, states[phase] = actor.world.step(past[phase],states[phase],delta)
            past[phase] = z
        if decision:
            p = (torch.as_tensor(obs[1],device=device,dtype=torch.float32)-actor.pm)/actor.ps
            w = actor.query(z, states[phase]) if engine.world else engine.empty_w
            plan = (engine.plan(v, w, p, bank[t//8])*actor.ad + actor.am).cpu().numpy()
            assert plan.shape == (10,50,2) and np.isfinite(plan).all()
            if t == 0:
                first_plan = plan.copy()
                stamp['first_plan_sha'] = digest(plan)
                stamp['same_first_plan_as_study'] = (stamp['first_plan_sha']==ref['first_plan_sha'])
        obs, _ = env.call("step",plan[:,t%8:t%8+1])
        assert np.array_equal(obs[6][:,0],alive)
        alive = ~obs[6][:,4].astype(bool)
        if not alive.any():
            break
        if engine.world:
            offsets=(offsets+[np.where(alive[:,None],obs[5][:,0],0.)])[-5:]
    assert not alive.any()
    env.pool=None
    stamp["elapsed"] = time.monotonic()-start
    return env,stamp,first_plan


def run(base,fresh,bundle):
    import torch
    import paired_train
    from models import q
    from path_masks import ARMS, init_actor, load_weights, train_rms, Runner
    from cadence import base_draws, digest
    code = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in
        ("run_paths.py","path_masks.py","accelerate_eval.py"))).hexdigest()
    pool=q.Pool(5)
    print("BEGIN",time.strftime("%F %T"),code,torch.cuda.get_device_name(),flush=True)
    try:
        with torch.no_grad(), ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as cpu:
            actor=init_actor(fresh,bundle)
            rms=train_rms(fresh)
            engine=None
            pending=[]
            # Start with reserved scenes. Interleave the two SFT fits every five blocks.
            for first,split in [(73000,"new"),(1000,"eval")]:
                banks=list(base_draws(first,actor.pm.device))
                for half in (0,5):
                    for seed in (1000,2000):
                        key=load_weights(actor,fresh,bundle,seed)
                        reference=read(fresh/f'study2/Hybrid-{seed}/{split}-40000.json')
                        assert reference['sha']==key and reference['step']==40000
                        print("FIT",first,seed,half,key,flush=True)
                        obs,_=pool.call("reset",np.arange(10)+first)
                        rgb=torch.from_numpy(obs[0]).cuda()
                        pos=torch.as_tensor(obs[1],device="cuda",dtype=torch.float32)
                        if engine is None:
                            engine=Runner(actor,rms,rgb,pos,banks[0][0])
                        else:
                            v=engine.front(rgb)
                            assert torch.equal(v,actor.front(rgb))
                            w=actor.query(actor.world.encode(v)[1],None)
                            engine.probe(v,w,(pos-actor.pm)/actor.ps,banks[0][0])
                        for i in range(half,half+5):
                            bank=banks[i]
                            for arm in ARMS:
                                if (bundle/'STOP').exists() or (fresh/'STOP').exists():
                                    raise RuntimeError("Paused")
                                folder=base/f"{first}-{seed}-{i}-{arm}"
                                stamp=dict(first=first,seed=seed,weight=key,arm=arm,block=i,code=code,
                                           base_stream=digest(bank.cpu().numpy()),train_rms=rms)
                                if folder.with_suffix('.json').is_file():
                                    record=read(folder.with_suffix('.json'))
                                    assert all(record[k]==v for k,v in stamp.items())
                                    assert checksum(folder.with_suffix('.npz'))==record['archive']
                                    continue
                                pending=[j for j in pending if not (j.done() and j.result())]
                                if len(pending)>=3:
                                    pending.pop(0).result()
                                args=collect(pool,engine,bank,stamp,reference["blocks"][i])
                                pending.append(cpu.submit(archive,folder,*args))
                                print("ROLLED",folder.name,round(stamp["elapsed"],2),
                                      int(torch.cuda.max_memory_allocated()/2**20),flush=True)
                                del args
            for j in pending:
                j.result()
            assert len(list(base.glob("*.json")))==160
            print("COMPLETE",time.strftime("%F %T"),flush=True)
    finally:
        pool.close()


if __name__=="__main__":
    bundle=Path(os.environ['W'])
    base=bundle/"results"
    base.mkdir(exist_ok=True)
    with (bundle/"inference.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(base,Path(os.environ['F']),bundle)
