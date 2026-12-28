"""Encode four fixed starts from the recorded 10 Hz RGB observations, with no resimulation."""
import sys
from pathlib import Path
import numpy as np
import subprocess

root=Path(sys.argv[1])
for stage in ['sft','rl']:
    path=root/f'test-{stage}.npz'
    if not path.exists():
        continue
    with np.load(path) as payload:
        samples=[payload[str(i)] for i in (1000,1007,1013,1019)]
    movie=path.with_suffix('.mp4')
    with subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y',
                            '-f','rawvideo','-pix_fmt','rgb24','-s','192x192','-r','10',
                            '-i','pipe:0','-vf','scale=768:768:flags=neighbor',
                            '-c:v','libx264','-crf','18','-threads','2','-pix_fmt','yuv420p',
                            '-movflags','+faststart',str(movie)],stdin=subprocess.PIPE) as ff:
        for frame in range(max(map(len,samples))):
            a,b,c,d=[x[min(len(x)-1,frame)] for x in samples]
            tile=np.vstack([np.hstack([a,b]),np.hstack([c,d])])
            ff.stdin.write(tile.tobytes())
        ff.stdin.close()
        assert ff.wait()==0
    print(movie)
