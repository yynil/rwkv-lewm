"""Rebuild the PushT figure from the three sibling CSV files with Matplotlib."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
STYLES = {
    "I-TS": ("#007A75", "o", "Transformer · window"),
    "I-RS": ("#C14E20", "s", "RWKV · window"),
    "I-RSF": ("#76449C", "D", "RWKV · full BPTT"),
    "I-RS8": ("#295EA9", "^", "RWKV · TBPTT-8"),
}


def load(name):
    with (HERE / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    training = load("training.csv")
    validation = load("validation.csv")
    direct = load("direct.csv")
    epochs = sorted({int(r["epoch"]) for r in training})
    fig, grid = plt.subplots(2, 3, figsize=(14, 8))
    fig.subplots_adjust(top=0.775, bottom=0.105, left=0.065, right=0.975, hspace=0.52, wspace=0.26)
    fig.text(0.05, 0.934, "PushT   /   SADL + INTACT", fontsize=21, weight="bold", color="#142e43")
    fig.text(0.97, 0.938, f"Epoch {epochs[-1]} of 10    ·    Seed 3072", ha="right", fontsize=13)
    for arm, (color, marker, label) in STYLES.items():
        train = [r for r in training if r["arm"] == arm]
        val = [
            r for r in validation
            if r["arm"] == arm and r["bn"] == "cal" and r["primary"] == "1"
        ]
        assert [int(r["epoch"]) for r in train] == [int(r["epoch"]) for r in val] == epochs
        hits = []
        for epoch in epochs:
            rows = [r for r in direct if r["arm"] == arm and int(r["epoch"]) == epoch]
            assert sum(int(r["cases"]) for r in rows) == 111
            hits.append(sum(int(r["successes"]) for r in rows))
        series = [
            [float(r["loss"]) for r in train],
            [float(r["mse"]) for r in val],
            [float(r["relative"]) for r in val],
            [float(r["H_erank_cov"]) for r in val],
            [float(r["shuffled"]) / float(r["mse"]) - 1 for r in val],
            hits,
        ]
        for ax, ys in zip(grid.flat, series):
            ax.plot(epochs, ys, label=f"{arm}   {label}", color=color, marker=marker,
                    markeredgewidth=1.5, markerfacecolor="white", linewidth=2, markersize=6)
    titles = (
        "Training loss", "Validation MSE", "MSE / persistence",
        "Encoder H effective rank", "MSE increase after action shuffle", "Direct hits out of 111",
    )
    for ax, title in zip(grid.flat, titles):
        ax.set_title(title, fontsize=12, loc="left", weight="bold", pad=10, color="#142e43")
        ax.set_xticks(epochs)
        ax.set_xlim(0.8, epochs[-1] + 0.2)
        ax.tick_params(length=0, pad=6, colors="#41566a")
        ax.grid(axis="y", color="#dbe4eb", linewidth=0.8)
        ax.spines[:].set_visible(False)
    grid[0, 2].axhline(1, color="#47586b", linestyle="--", linewidth=1)
    grid[1, 1].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    grid[1, 2].yaxis.set_major_locator(MaxNLocator(integer=True))
    grid[1, 2].set_ylim(bottom=0)
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.903), ncol=4, frameon=False, fontsize=11)
    fig.text(0.05, 0.023, "Horizontal axes show epochs. Validation and Direct use train-only BN "
             "calibration. A ratio below 1 beats persistence.", fontsize=11, color="#364e61")
    fig.savefig(HERE / "curves.png", dpi=140, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
