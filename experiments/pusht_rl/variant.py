"""Materialize a second independent run. Keep every training and scoring choice fixed."""
from pathlib import Path
import shutil
import sys
from textwrap import indent

NEW = """mask = cv2.inRange(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 116, 172)
n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
if n > 1:
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    mask = (labels == largest).astype(np.uint8)"""
OLD = "    mask = cv2.inRange(img, (65, 78, 66), (184, 184, 202))"

def materialize(base, dest):
    assert not dest.exists()
    dest.mkdir()
    code = dest / "code"
    code.mkdir()
    for f in Path(__file__).resolve().parent.iterdir():
        if f.is_file() and f.suffix in ('.sh','.py'):
            shutil.copyfile(f,code/f.name)
    mask=code/"vision.py"
    text=mask.read_text()
    assert text.count(OLD)==1
    mask.write_text(text.replace(OLD,indent(NEW,"    ")))
    (dest/"logs").mkdir()
    (dest/"data").mkdir()
    for f in ('rgb.bin','train.npz','cal-10-B.pt'):
        (dest/"data"/f).symlink_to((base/"data"/f).resolve(strict=True))
    (dest/"deps").symlink_to((base/"deps").resolve(strict=True),target_is_directory=True)

if __name__=="__main__":
    materialize(*map(Path,sys.argv[1:]))
