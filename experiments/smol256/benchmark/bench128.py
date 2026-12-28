"""Isolated 4090 crossover from pinned step 18. No production writes."""
import gc
import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import fast256 as f
from fast256 import base, w

clock = time.monotonic


def compare(arm, rank, folder):
    assert __debug__ and torch.cuda.device_count() == 1
    assert '4090' in torch.cuda.get_device_name()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = w.SEEDS[rank]
    with base.experiment(arm) as policy:
        assert w.ROOT.resolve() not in folder.resolve().parents
        with f.schedule(policy):
            cfg = w.config(seed)
        state = w.make(seed)
        model = state[0]
        rows = w.manifests()['train']
        batches = list(w.cur.schedule(1))
        ids = np.concatenate([batches[18][0], batches[19][0]])
        assert batches[18][1] == batches[19][1] == 0 and len(set(ids)) == 256
        order = [64, 128] if rank == 0 else [128, 64]
        with patch.object(f, 'CHUNK', 128), patch.object(w, 'visual_grid', f.cached_grid):
            warm = w.batch(ids[:4], 64, 0, rows)
            for chunk in order:
                with patch.object(w, 'CHUNK', chunk):
                    w.update(state, warm, False)
            del warm
            print('warm', arm, seed, order, flush=True)
            for size in (128, 256):
                start = clock()
                data = w.batch(ids[:size], 64, 0, rows)
                prep = clock()-start
                records = []
                for chunk in (order if size == 128 else order[::-1]):
                    history = w.restore(folder, state, cfg)
                    assert len(history) == 18 and history[-1]['step'] == 18
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()
                    with patch.object(w, 'CHUNK', chunk):
                        torch.cuda.synchronize()
                        begin = time.time()
                        start = clock()
                        r = w.update(state, data, False)
                        torch.cuda.synchronize()
                        train = clock() - start
                    assert r['active_visual'] == 197
                    with tempfile.TemporaryDirectory(dir=folder) as tmp:
                        start = clock()
                        w.commit(Path(tmp), state, dict(cfg, benchmark=True, batch=size, visual_chunk=chunk),
                                 history + [dict(step=19, ids=ids[:size].tolist(), epoch=1, batch=19,
                                                 length=64, anchor=0, seconds=train+prep, **r)])
                        save = clock() - start
                    rec = dict(arm=arm, seed=seed, chunk=chunk, batch=size, start=begin, prep=prep,
                               train=train, save=save, update=train+prep, total=train+prep+save,
                               fps=size*65/(train+prep+save), **r)
                    records.append(rec)
                    w.atomic(folder / f'b{size}-c{chunk}.json', rec)
                    print('trial', arm, seed, size, chunk, prep, train, save, r['peak_MiB'], r['loss'], flush=True)
                del data
                if size == 128:
                    t = {r['chunk']: r['update'] for r in records}
                    gain = t[64] / t[128] - 1
                    w.atomic(folder/'gain.json',dict(gain=gain))
                    other = folder.parent / str(int(folder.name)^1) / 'gain.json'
                    deadline = clock()+90
                    while not other.exists() and clock()<deadline:
                        time.sleep(1)
                    second = json.loads(other.read_text())['gain'] if other.exists() else -1
                    if min(gain,second)>0 and (gain+second)/2 >= .05:
                        print('clear B128 improvement',gain,second,flush=True)
                        break
                    print('inconclusive B128, testing B256',gain,second,flush=True)


if __name__ == '__main__':
    compare(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]))
