"""Generate an aggregate report from the separate static and closed-loop diagnostics."""

import json
from pathlib import Path
import numpy as np
from math import comb


def matched(left, right):
    x = np.array([int(q["success"]) for q in left]) - np.array([int(q["success"]) for q in right])
    gained = int(sum(x == 1))
    lost = int(sum(x == -1))
    n = gained + lost
    p = min(1, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)
    return gained, lost, p


def summarize(root):
    labels = {
        "clean": "Clean",
        "both": "Both paths dark",
        "pose": "Only pose dark",
        "vit": "Only ViT dark",
        "corrected": "Both dark, then corrected",
        "oracle": "Clean + privileged pose",
    }
    logs = {}
    for k in labels:
        raw = json.loads((root / (k + ".json")).read_text())
        rows = raw["rows"]
        assert [r["seed"] for r in rows] == list(range(540000, 540100))
        assert all(r["success"] == (r["coverage"] > 0.95) and 0 < r["steps"] <= 300 for r in rows)
        assert sum(r["success"] for r in rows) == raw["summary"]["hits"]
        logs[k] = rows
    s = [
        "# PushT · visual robustness of the Hybrid policy",
        "",
        "## Matched simulator rollouts",
        "",
        "V3-A, training seed 1000, final SFT EMA, before PPO. Each condition uses the same 100 additional starts (540000–540099) and the same Flow draws. These starts are outside the V3 screening, monitoring and fixed test panels. All conditions use the existing JEPA encoder on CPU. The pose path supplies geometric inputs. The ViT path feeds visual and recurrent features. A dark path receives RGB multiplied by 0.6 before conversion back to uint8.",
        "",
        "| Condition | Success /100 | Mean peak coverage | Gained vs clean | Lost vs clean | Paired p |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, name in labels.items():
        v = logs[k]
        g, l, p = matched(v, logs["clean"])
        vals = "— | — | —" if k == "clean" else f"{g} | {l} | {p:.4g}"
        s.append(
            f"| {name} | {sum(r['success'] for r in v)} | {np.mean([r['coverage'] for r in v]):.3f} | {vals} |"
        )
    s += [
        "",
        "The correction rescales each dark frame so its 95th percentile reaches 255, exploiting the white background. This is an exploratory intervention on uniform dimming. Local shadows were tested only on static images. The privileged condition replaces only the pose estimate with simulator labels and is diagnostic only. A policy trained on estimated poses can respond differently to exact poses. Neither intervention was used in the main training run. Paired p-values are exact two-sided McNemar tests, unadjusted for multiple comparisons. One policy seed cannot measure training variability.",
        "",
        "## Frozen feature probes",
        "",
        "Each cell gives median position error in units of the 512-wide workspace and median heading error in degrees. Lower is better. The first row uses V2 geometry directly. All other rows use separate linear ridge probes trained on clean reset images. No closed-loop score is attributed to DeiT.",
        "",
        "| Readout | Clean | Dark | Partial shadow | Pixel noise | Dark corrected |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    probes = json.loads((root / "probe.json").read_text())
    for k, name in [
        ("pose", "Fixed gray mask"),
        ("JEPA-CLS", "JEPA CLS"),
        ("JEPA-Z", "JEPA projected Z"),
        ("DeiT-CLS", "DeiT CLS"),
        ("JEPA-grid4", "JEPA 4×4 patches"),
        ("DeiT-grid4", "DeiT 4×4 patches"),
    ]:
        cells = []
        for key in ("clean", "dark", "shadow", "noise", "dark_corrected"):
            r = probes[k][key]
            assert r["invalid"] == 0
            cells.append(f"{r['xy_med']:.2f} / {r['angle_valid_med']:.2f}°")
        s.append("| " + name + " | " + " | ".join(cells) + " |")
    s += [
        "",
        "The simulator supplies 1,280 additional independent reset seeds beginning at 550000. Fit on 768 clean examples, tune regularization on 256, then refit on all 1,024 clean examples and evaluate the same 256 held-out scenes under each transformation. No backbone or policy weights are updated. Shadows multiply part of each image by 0.5 with a soft vertical transition. Noise is independent Gaussian with standard deviation 25 on the 0–255 scale. Predictions are unconstrained, so errors can exceed the workspace width.",
        "",
        "Both encoders receive the same full image resized to 224 with bilinear interpolation and ImageNet normalization. JEPA is the PushT-trained ViT-Tiny/14 (5,538,432 parameters, including the pooler). The [ImageNet DeiT-Tiny/16](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k/tree/80e968688553f219e4a86f940ed945a23709c16f) has 5,524,416 encoder parameters. A 4×4 grid pools 16 local patch features of width 192 instead of using the single CLS vector. Readout dimension and patch size differ, so these comparisons do not identify a causal effect of pretraining alone.",
        "",
        "[Reproduction code](../../experiments/pusht_rl_v3/lighting/README.md) · [Main V3 study](README.md)",
    ]
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    print(summarize(Path.cwd()), end="")
