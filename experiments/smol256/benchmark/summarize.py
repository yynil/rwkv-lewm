"""Aggregate the paired benchmark. Never export individual timings or IDs."""
import csv
from datetime import datetime
from pathlib import Path
import json
import math
import statistics as st
import sys

ROOT = Path(__file__).resolve().parent


def samples():
    points = {i: [] for i in range(4)}
    with (ROOT/"gpu.csv").open() as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            if len(row) == 10:
                t = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
                points[int(row[1])].append((t, float(row[2]),float(row[4])))
    return points


def load():
    points = samples()
    runs = {}
    for gpu in range(4):
        for path in sorted((ROOT/str(gpu)).glob("b*-c*.json")):
            r = json.loads(path.read_text())
            assert r['arm'] == ('full' if gpu < 2 else 'hybrid')
            assert r['seed'] == 1000*(1+gpu%2)
            assert r['active_visual'] == 197
            assert all(math.isfinite(x) for x in r.values() if isinstance(x,float))
            assert abs(r['sadl']-.01*r['sadl_raw']) < 1e-5
            assert math.isclose(r['total'],r['prep']+r['train']+r['save'])
            key = r['arm'],r['batch'],r['chunk'],r['seed']
            assert key not in runs
            interval = [(u,p) for t,u,p in points[gpu] if r['start'] <= t < r['start']+r['train']]
            if len(interval) >= r['train']-2:
                r['gpu_pct'] = st.mean(x[0] for x in interval)
                r['power_W'] = st.mean(x[1] for x in interval)
            runs[key]=r
    return runs


def summarize(runs):
    table = {}
    for arm in ('full','hybrid'):
        for b in (128,256):
            for c in (64,128):
                values = [r for key,r in runs.items() if key[:3] == (arm,b,c)]
                if not values:
                    continue
                avg = lambda field: st.mean(v[field] for v in values)
                info = dict(n=len(values), prep=avg("prep"), train=avg("train"),
                            save=avg("save"), update=avg("update"), total=avg("total"),
                            fps=b*65/avg("total"), fps_no_save=b*65/avg("update"),
                            peak_GiB=max(v["peak_MiB"] for v in values)/1024)
                if all('gpu_pct' in r for r in values):
                    info.update(gpu_pct=avg('gpu_pct'),power_W=avg('power_W'))
                table[f"{arm}_{b}_{c}"] = info
                print(arm,b,c, {k:round(v,3) for k,v in info.items()})
            pairs = [(runs[arm,b,64,s],runs[arm,b,128,s]) for s in (1000,2000)
                     if all((arm,b,c,s) in runs for c in (64,128))]
            if len(pairs) != 2:
                continue
            assert all(x['prep'] == y['prep'] for x,y in pairs)
            gains = [100*(x["update"]/y["update"]-1) for x,y in pairs]
            result = dict(mean_gain_pct=st.mean(gains),min_gain_pct=min(gains),max_gain_pct=max(gains),
                          clear=min(gains)>0 and st.mean(gains)>=5,
                          max_abs_delta={k:max(abs(x[k]-y[k]) for x,y in pairs)
                                         for k in ('pred','loss','grad','visual_grad','ar64','H_energy','Z_energy')})
            table[f"{arm}_{b}"] = result
            print(arm,b,result)
    return table


if __name__ == '__main__':
    summary = summarize(load())
    if len(sys.argv) == 2:
        Path(sys.argv[1]).write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
