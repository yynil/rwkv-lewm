"""Export only aggregate world metrics. All views use the matching seed 1000."""
import json
from pathlib import Path
from statistics import mean

from .audit_screen import (ARMS, HORIZONS, SEED, STEPS, gate, read, run_dir, validation,
                           verify_trial)

LABELS = ("0.01", "0.03", "0.10")


def summarize(v):
    result = {}
    for name in ("H", "Z"):
        result[name] = {k: v[name][k] for k in
                        ("energy", "erank_cov", "erank_svd", "top1", "top10")}
    errors = v["errors"]
    for t in ["mean", "late"] + [f"t{k}" for k in HORIZONS]:
        y = {k: errors[k][t] for k in
             ("free", "free_shuffled", "static", "observed", "shuffled", "persistence")}
        for key, ref, shuffled in (("observed", "persistence", "shuffled"),
                                   ("free", "static", "free_shuffled")):
            y[key + "_ratio"] = y[key]/y[ref] if y[ref] > 0 else None
            y[key + "_delta"] = y[shuffled]-y[key]
            y[key + "_gap_pct"] = 100*y[key + "_delta"]/y[key] if y[key] > 0 else None
        result[t] = y
    return result


def collect(root):
    ready = gate(root, weights=False)
    items = {}
    for arm in ARMS:
        for label in LABELS:
            folder = run_dir(root, arm, label)
            item = items[arm+"_"+label] = dict(steps=0, epochs=[], done=False)
            if not (folder/"world.json").exists():
                continue
            if label != "0.01":
                assert ready
                item["done"] = verify_trial(root, arm, label)
            else:
                item["done"] = (folder/"world-done.json").exists()
            world = read(folder/"world.json")
            assert world["spec"]["seed"] == SEED and world["spec"]["sadl"] == float(label)
            rows = world["rows"]
            item["steps"] = len(rows)
            item["training"] = [{k:r[k] for k in (
                "step","epoch","loss","pred","ar64","grad","sadl","supply","demand",
                "H_energy","Z_energy","sadl_h_grad") if k in r} for r in rows]
            for epoch in range(1,11):
                if not (folder/f"val-{epoch:02}-cal.json").exists():
                    break
                assert len(rows) >= sum(3072//t for t in world["spec"]["stages"][:epoch])
                item["epochs"].append({bn:summarize(validation(folder,epoch,bn))
                                       for bn in ("raw","cal")})
    return items


def render(root, dest):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    items = collect(root)
    dest.mkdir(exist_ok=True, parents=True)
    common = min(len(r["epochs"]) for r in items.values())
    common_step = min(r["steps"] for r in items.values())
    data = dict(seed=SEED, common_epochs=common, common_step=common_step, runs=items)
    lines = ["# PushT · SADL weight screen", "",
             "[Training status](../README.md) · [Protocol](../../../experiments/smol256/sadl_screen/README.md) · "
             "[Metrics](summary.json)", "",
             "World models only. Seed 1000. The two running baseline seeds per architecture finish first. "
             "Further seeds and all control stages are on hold.", "",
             "| Architecture | SADL | Committed steps | Validated epochs |",
             "|---|---:|---:|---:|"]
    for key, r in items.items():
        arm, label = key.split("_")
        lines.append(f"| {arm.title()} | {label} | {r['steps']}/{STEPS} | {len(r['epochs'])}/10 |")
    lines.extend(["", "![World training and calibrated validation](curves.png)", "",
                  "Compare the same epochs across all six runs. H and Z are measured before and after "
                  "projection. Covariance and singular-value ranks use entropy effective rank. "
                  "Ratios below one beat persistence for observed inputs or the initial latent for free rollouts. "
                  "Action gap is 100 × (shuffled MSE − correct MSE) / correct MSE. "
                  "A positive value favors the correct actions. A single seed does not establish control success."])
    if common_step:
        lines.extend(["", f"## Paired training through step {common_step}", "",
                      "Means over the last ten shared steps or all available steps if fewer.", "",
                      "| Run | Loss | Step MSE | AR64 | Weighted SADL | Clip rate |",
                      "|---|---:|---:|---:|---:|---:|"])
        for key, r in items.items():
            rows = r["training"][max(0, common_step-10):common_step]
            vals = [f"{mean(x[k] for x in rows):.5f}" for k in ("loss","pred","ar64","sadl")]
            lines.append(f"| {key} | " + " | ".join(vals) + f" | {mean(x['grad']>1 for x in rows):.1%} |")
    if not common:
        lines.extend(["", "Waiting for the first shared validation epoch."])
    for bn in ("raw", "cal") if common else ():
        lines += ["", f"## Epoch {common} · {bn} BN", "",
                  "| Run | H cov / SVD | Z cov / SVD | Observed / persistence | Free 64 | Free 256 | Free 512 | Free / static | Observed gap | Free gap |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        def fmt(x, pct=False):
            return "—" if x is None else (f"{x:+.3f}%" if pct else f"{x:.4f}")
        for key, r in items.items():
            v = r["epochs"][common-1][bn]
            vals = [f"{v[k]['erank_cov']:.2f} / {v[k]['erank_svd']:.2f}" for k in ("H","Z")]
            vals += [fmt(v["mean"]["observed_ratio"])]
            vals += [fmt(v[f"t{t}"]["free"]) for t in (64,256,512)]
            vals += [fmt(v["mean"]["free_ratio"])]
            vals += [fmt(v["mean"][k+"_gap_pct"], True) for k in ("observed","free")]
            lines.append(f"| {key} | " + " | ".join(vals) + " |")
    fig, axes = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    for ax, (name, title) in zip(axes.flat, (
            ("loss", "Training loss"), ("pred", "Training one-step MSE"),
            ("H", "H covariance rank"), ("Z", "Z covariance rank"),
            ("free_ratio", "Free rollout MSE / static MSE"),
            ("free_gap_pct", "Free rollout action gap (%)"))):
        train = name in ("loss","pred")
        for arm, style in zip(ARMS, ("-", "--")):
            for label, color in zip(LABELS, ("#51677b","#008675","#c3561a")):
                r = items[arm+"_"+label]
                if train:
                    vals = [v[name] for v in r.get("training", [])]
                else:
                    vals = [v["cal"][name]["erank_cov"] if name in ("H","Z")
                            else v["cal"]["mean"][name] for v in r["epochs"]]
                if not vals:
                    continue
                ax.plot(range(1,len(vals)+1),vals,ls=style,color=color,lw=1.5,
                        marker=None if train else "o",ms=3,label=arm.title()+" "+label)
        if name in ("free_ratio","free_gap_pct"):
            ax.axhline(float(name=="free_ratio"),color="#888888",ls=":",lw=1)
        ax.set(title=title, xlabel="Step" if train else "Epoch")
        ax.grid(alpha=.18)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if not train:
            ax.set_xlim(.8,10.2)
    if axes[0,0].lines:
        axes[0,0].legend(ncol=2,fontsize=8)
    fig.suptitle("PushT  /  SADL     •     seed 1000     •     calibrated validation")
    fig.savefig(dest/"curves.png",dpi=140)
    plt.close(fig)
    (dest/"README.md").write_text("\n".join(lines)+"\n")
    (dest/"summary.json").write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
