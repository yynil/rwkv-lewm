"""Fetch the pinned LeRobot train split. Verify the full AV1 and Parquet pair."""
from pathlib import Path
import hashlib, subprocess
import numpy as np
import pyarrow.parquet as pq

REV = "7628202a2180972f291ba1bc6723834921e72c19"
FILES = {
    "data/chunk-000/file-000.parquet": "9abc0431f12d10c33b5b37b1bf1e6e557c8ae1c8c29fb86658969e48fcbbbf01",
    "videos/observation.image/chunk-000/file-000.mp4": "f58d11857651dad5983c021b56a50a68a6ce19068834c1fb5cac099219fb3a78",
}
root = Path("data")
root.mkdir(exist_ok=True)
for key, expected in FILES.items():
    p = root / Path(key).name
    if not p.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "3", f"https://huggingface.co/datasets/lerobot/pusht/resolve/{REV}/{key}", "-o", str(p)], check=True)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
tab = pq.read_table(root / "file-000.parquet")
ep = tab["episode_index"].to_numpy()
frame = tab["frame_index"].to_numpy()
assert len(ep) == 25650 and np.array_equal(np.unique(ep), np.arange(206))
assert np.array_equal(np.where(np.diff(ep), 0, frame[:-1]+1), frame[1:]) and frame[0] == 0
fields = {k: np.stack(tab[v].to_numpy()) for k,v in [('pos','observation.state'),('act','action')]}
for a in fields.values():
    assert a.shape == (25650,2) and np.isfinite(a).all()
np.savez(root / "train.npz", ep=ep, frame=frame, **fields)
tmp = root / "rgb.tmp"
subprocess.run(["ffmpeg","-loglevel","error","-threads","2","-i",str(root / "file-000.mp4"),"-threads","1","-pix_fmt","rgb24","-f","rawvideo","-y",str(tmp)],check=True)
assert tmp.stat().st_size == len(ep)*96*96*3
tmp.replace(root / "rgb.bin")
print(REV, len(ep), len(set(ep)), fields['act'].min(), fields['act'].max())
