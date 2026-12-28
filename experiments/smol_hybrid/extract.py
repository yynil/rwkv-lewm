"""Prepare private assets from locally downloaded, pinned HF files."""
from pathlib import Path
import argparse
from tower import ROOT, VISION, sha

def extract(path, offset, length, digest):
    with path.open('rb') as f:
        f.seek(offset)
        out=f.read(length)
    import hashlib
    if len(out)!=length or hashlib.sha256(out).hexdigest()!=digest:
        raise ValueError('Wrong model revision or an incomplete file')
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('weights',type=Path)
    parser.add_argument('vlm_config',type=Path)
    args=parser.parse_args()
    cfg=args.vlm_config
    assert sha(cfg)=='ea6bc1237e96247f6258de3e202e2e62b93d6f386dc47e7b36b5588bf3a15e17'
    files={'vlm.json':cfg.read_bytes(),
           'lerobot.header':extract(args.weights,0,262144,'44655284e6823474b07f9d99f7a36528f4c289a637d91df00dbb3f158c141f0b'),
           'vision.bin':extract(args.weights,733846472,172866048,VISION)}
    dest=ROOT/'assets'
    dest.mkdir(exist_ok=True)
    for name,content in files.items():
        target=dest/name
        if target.exists():
            assert target.read_bytes()==content
        else:
            with target.open('xb') as f:
                f.write(content)

if __name__=='__main__':
    main()
