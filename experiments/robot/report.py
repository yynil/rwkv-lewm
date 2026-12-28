"""Build a local, network-free playback page and shareable summary without raw rollouts."""

import base64
import csv
import json
import statistics

from matplotlib import pyplot as plt
from movie import NAMES, OUT
from world import ROOT, TASKS, TEST, TRAIN, write


def uri(path):
    content = path.read_bytes()
    typ = "video/mp4" if path.suffix == ".mp4" else "image/png"
    return "data:" + typ + ";base64," + base64.b64encode(content).decode()


def read(stem):
    return json.loads((ROOT / "results" / f"{stem}.json").read_text())


def build():
    tasks = []
    summary = []
    rows = []
    keys = ["0", "1", "4", "12", "24", "48", "reset", "expert"]
    fig, axs = plt.subplots(
        2, 1, figsize=(10.5, 7.5), gridspec_kw={"height_ratios": [1, 1.22]}, layout="constrained"
    )
    fig.patch.set_facecolor("#f8fafc")
    ax = axs[0]
    counts = []
    for i, t in enumerate(TASKS):
        hist = read(t + "-loss")
        test = read(t + "-test")
        assert test["test_seeds"] == list(TEST)
        runs = test["runs"]
        assert all([e["seed"] for e in vals] == list(TEST) for vals in runs.values())
        scores = [sum(s["success"] for s in runs[k]) for k in keys]
        counts.append(scores)
        scores = dict(zip(keys, scores, strict=True))
        curve = [v["mse"] for v in hist]
        tasks.append(
            dict(
                name=NAMES[i],
                id=t,
                video=uri(OUT / (t + ".mp4")),
                scores=scores,
                curve=curve,
                steps=test["limit"],
            )
        )
        ax.plot(
            range(49),
            curve,
            label=t,
            linewidth=2.1,
            color=["#007971", "#355bae", "#be5421", "#8841a4"][i],
        )
        summary.append(
            dict(
                task=t,
                train_episodes=len(TRAIN),
                test_episodes=len(TEST),
                step_limit=test["limit"],
                success=scores,
                loss_start=curve[0],
                loss_final=curve[-1],
            )
        )
        for k in keys:
            rows.append(
                [
                    t,
                    k,
                    len(TEST),
                    scores[k],
                    scores[k] / len(TEST),
                    "" if not k.isdigit() else f"{curve[int(k)]:.8f}",
                    round(statistics.mean(x["steps"] for x in runs[k]), 1),
                ]
            )
    ax.legend(ncol=2, frameon=False, loc="upper right", fontsize=9)
    ax.set_facecolor("#f8fafc")
    ax.set_xlabel("Readout epoch")
    ax.set_ylabel("Action MSE  /  log scale")
    ax.set_yscale("log")
    ax.grid(alpha=0.19)
    ax.spines[:].set_visible(False)
    ax.set_xlim(0, 48)
    ax.set_xticks([0, 4, 12, 24, 36, 48])
    ax.set_title(
        "Meta-World    /    Frozen PushT Hybrid + four task-specific readouts",
        loc="left",
        fontweight="bold",
        fontsize=15,
        pad=13,
    )
    ax = axs[1]
    ax.imshow(counts, cmap="BuGn", vmin=-2, vmax=23, aspect="auto")
    ax.set_yticks(range(4), TASKS)
    ax.set_xticks(range(8), ["Init", "Ep 1", "Ep 4", "Ep 12", "Ep 24", "Ep 48", "Reset", "Expert"])
    ax.tick_params(length=0, pad=8)
    ax.set_title(
        "Closed-loop successes out of 20 paired starts per task",
        loc="left",
        fontweight="bold",
        fontsize=13,
        pad=12,
    )
    ax.spines[:].set_visible(False)
    for i in range(4):
        for j in range(8):
            ax.text(
                j,
                i,
                counts[i][j],
                va="center",
                ha="center",
                color="white" if counts[i][j] > 12 else "#102236",
                fontweight="bold",
                fontsize=13,
            )
    ax.axvline(5.5, color="white", linewidth=3)
    ax.set_xlabel(
        "Simulator state and goal provided. Reset clears memory each step at epoch 48.", labelpad=14
    )
    fig.savefig(OUT / "curves.png", dpi=150)
    plt.close(fig)
    with (OUT / "metrics.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "task",
                "checkpoint",
                "trials",
                "successes",
                "success_rate",
                "train_action_mse",
                "mean_episode_length",
            ]
        )
        w.writerows(rows)
    vision = read("camera") if (ROOT / "results/camera.json").exists() else []
    if vision:
        assert [e["seed"] for e in vision] == list(TEST[: len(vision)])
    aux = []
    for name in (
        "AlohaTransferCube-v0",
        "AlohaInsertion-v0",
        "libero_spatial",
        "libero_10",
        "robocerebra",
    ):
        if (ROOT / f"results/{name}.json").is_file():
            aux.append(read(name))
    v = dict(
        n=len(vision),
        wins=sum(x["success"] for x in vision),
        mean_initial_mm=1000 * statistics.mean(x["initial_xy_m"] for x in vision)
        if vision
        else None,
        mean_episode_mm=1000 * statistics.mean(x["avg_xy_m"] for x in vision) if vision else None,
    )
    write(OUT / "summary.json", dict(tasks=summary, vision=v, environment_checks=aux))
    other = [{**entry, "img": uri(OUT / (entry["env"] + ".png"))} for entry in aux]
    doc = (ROOT / "report.html").read_text()
    data = json.dumps(
        dict(tasks=tasks, other=other, camera=v, vision=uri(OUT / "push-v3-vision.mp4")),
        ensure_ascii=False,
    )
    out = OUT / "MetaWorld.html"
    out.with_suffix(".tmp").write_text(doc.replace("/*INLINE*/", data))
    out.with_suffix(".tmp").replace(out)
    print("camera", v, "checks", len(other))


if __name__ == "__main__":
    build()
