"""Rebuild the validation table and figures from aggregate data, offline."""

import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean

from .protocol import EPOCHS, METHODS, REPLICATION, SEEDS, UPDATES, select, validate_at

RESULTS = Path("results")
FIGURES = Path("figures")
COLORS = {"bce": "#3265a8", "joint": "#be491d"}
INK, MUTED = "#162e43", "#475f72"


def read_history(name, folder, seeds):
    groups = {(s, m): [] for s in seeds for m in METHODS}
    with (folder / f"{name}.csv").open() as f:
        for row in csv.DictReader(f):
            key = int(row.pop("seed")), row.pop("method")
            groups[key].append(
                {
                    k: int(v) if k in ("step", "epoch") else float(v) if v else None
                    for k, v in row.items()
                }
            )
    return groups


def load(folder=RESULTS, seeds=SEEDS):
    epochs, steps = (read_history(name, folder, seeds) for name in ("epochs", "steps"))
    every_ten = seeds == REPLICATION
    validation_fields = ("val_classification", "val_auroc")
    if every_ten:
        validation_fields += ("val_loss",)
    for key, history in steps.items():
        if len(history) != UPDATES * EPOCHS or len(epochs[key]) != EPOCHS:
            raise ValueError(f"Wrong selection window for {key}")
        for i, row in enumerate(history):
            epoch, batch = divmod(i, UPDATES)
            scheduled = validate_at(key[1], epoch + 1, batch + 1, every_ten=every_ten)
            if (
                row["step"] != i + 1
                or row["epoch"] != epoch + 1
                or any((row[k] is not None) != scheduled for k in validation_fields)
            ):
                raise ValueError(
                    f"Unexpected update or validation for {key} at {i + 1}"
                )
            if batch + 1 == UPDATES and any(
                row[k] != epochs[key][epoch][k]
                for k in ("step", "epoch", *validation_fields)
            ):
                raise ValueError(f"Epoch and update histories disagree for {key}")
    return epochs, steps


def seed_ids(history):
    return sorted({seed for seed, _ in history})


def summarize(epochs, folder=RESULTS):
    selected = {k: select(rows) for k, rows in epochs.items()}
    intervals = json.loads((folder / "bootstrap.json").read_text())["estimates"]
    gains = {
        str(s): selected[s, "joint"]["val_auroc"] - selected[s, "bce"]["val_auroc"]
        for s in seed_ids(epochs)
    }
    gains["mean"] = mean(gains.values())
    for k, gain in gains.items():
        if not isclose(gain, intervals[k]["delta"], abs_tol=1e-12):
            raise ValueError("Archived intervals do not match these selected scores")
    return selected, gains, intervals


def table(selected, gains, intervals):
    lines = [
        "| Seed | BCE epoch | BCE AUROC | Joint epoch | Joint AUROC | Gain |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    seeds = seed_ids(selected)
    for s in seeds:
        a, b = (selected[s, m] for m in METHODS)
        lines.append(
            f"| {s} | {a['epoch']} | {a['val_auroc']:.4f} | {b['epoch']} | {b['val_auroc']:.4f} | {gains[str(s)]:+.4f} |"
        )
    a, b = (mean(selected[s, m]["val_auroc"] for s in seeds) for m in METHODS)
    lines.append(
        f"| **Mean** | | **{a:.4f}** | | **{b:.4f}** | **{gains['mean']:+.4f}** |"
    )
    lo, hi = intervals["mean"]["ci"]
    lines.extend(
        [
            "",
            f"The paired participant bootstrap gave a 95% interval of **[{lo:+.4f}, {hi:+.4f}]** for the mean gain.",
        ]
    )
    return "\n".join(lines) + "\n"


def load_roc(selected, folder=RESULTS):
    """Check each ordered validation curve against its selected epoch and AUROC."""
    import numpy as np

    curves = {key: [] for key in selected}
    with (folder / "roc.csv").open() as f:
        for row in csv.DictReader(f):
            key = int(row["seed"]), row["method"]
            if int(row["epoch"]) != selected[key]["epoch"]:
                raise ValueError(f"Wrong ROC checkpoint for {key}")
            curves[key].append((float(row["fpr"]), float(row["tpr"])))
    for key, points in curves.items():
        if (
            not points
            or points[0] != (0, 0)
            or points[-1] != (1, 1)
            or np.any(np.diff(points, axis=0) < 0)
        ):
            raise ValueError(f"Incomplete or unordered ROC curve for {key}")
        fpr, tpr = zip(*points, strict=True)
        if not isclose(
            np.trapezoid(tpr, fpr), selected[key]["val_auroc"], abs_tol=1e-12, rel_tol=0
        ):
            raise ValueError(f"Curve area disagrees with selected AUROC for {key}")
    return curves


def panel(plt, seeds, title, rows, height):
    fig, axes = plt.subplots(rows, 3, figsize=(12, height), squeeze=False, sharey="row")
    fig.subplots_adjust(
        left=0.075,
        right=0.98,
        bottom=0.64 / height,
        top=1 - 1.05 / height,
        wspace=0.14,
        hspace=0.32,
    )
    fig.text(0.04, 1 - 0.38 / height, title, fontsize=17, weight="bold")
    for x, m, label in [(0.68, "bce", "BCE"), (0.765, "joint", "BCE + JEPA + SIGReg")]:
        fig.text(
            x, 1 - 0.36 / height, label, color=COLORS[m], weight="bold", fontsize=11
        )
    for ax, s in zip(axes[0], seeds, strict=True):
        ax.set_title(f"Seed {s}", loc="left", fontsize=12, fontweight="bold", pad=10)
    for ax in axes.flat:
        ax.grid(axis="y", color="#dde5ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    return fig, axes


def save_plot(plt, fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


def plots(
    epochs, steps, selected, gains, intervals, *, folder=RESULTS, figures=FIGURES
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#d4dee6",
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 11,
        }
    )
    seeds = seed_ids(selected)
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = panel(plt, seeds, "Validation AUROC", 1, 3.95)
    for ax, seed in zip(axes[0], seeds, strict=True):
        ax.set(xticks=[1, 5, 9, 13, 17], xlabel="Epoch", ylim=(0.44, 0.80))
        for method, color in COLORS.items():
            key = seed, method
            best = selected[key]
            ax.plot(
                range(1, EPOCHS + 1),
                [r["val_auroc"] for r in epochs[key]],
                color=color,
                lw=2,
            )
            ax.scatter(
                best["epoch"],
                best["val_auroc"],
                color=color,
                s=80,
                edgecolor="white",
                lw=1.5,
                zorder=3,
            )
    save_plot(plt, fig, figures, "auroc")

    curves = load_roc(selected, folder)
    fig, axes = panel(plt, seeds, "Validation ROC curves", 1, 5.06)
    axes[0, 0].set_ylabel("True positive rate")
    for ax, seed in zip(axes[0], seeds, strict=True):
        ticks = np.linspace(0, 1, 6)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=ticks,
            yticks=ticks,
            xlabel="False positive rate",
            aspect="equal",
        )
        ax.plot([0, 1], [0, 1], color="#8899a7", lw=1.2, ls="--")
        for i, (method, color) in enumerate(COLORS.items()):
            key = seed, method
            best = selected[key]
            # Connect empirical ROC points directly so tied scores retain half credit.
            ax.plot(*zip(*curves[key], strict=True), color=color, lw=1.7, clip_on=False)
            ax.text(
                0.98,
                0.135 - 0.085 * i,
                f"Epoch {best['epoch']}  ·  AUC {best['val_auroc']:.4f}",
                ha="right",
                color=color,
                weight="bold",
                fontsize=10,
            )
    save_plot(plt, fig, figures, "roc")

    fig, axes = panel(plt, seeds, "Classification BCE by update", 2, 7.0)
    axes[0, 0].set_ylabel("Training  ·  50-update mean")
    # Use only the displayed rolling means to scale the shared training axis.
    axes[0, 0].set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
    axes[1, 0].set_ylabel("Validation")
    for i, seed in enumerate(seeds):
        top, bottom = axes[:, i]
        for ax in (top, bottom):
            ax.set(xticks=[1, 1000, 2000, 3111], xlim=(1, EPOCHS * UPDATES))
        top.tick_params(labelbottom=False)
        bottom.set_xlabel("Optimizer update")
        for method, color in COLORS.items():
            history = steps[seed, method]
            x = np.arange(1, len(history) + 1)
            y = [r["classification"] for r in history]
            top.plot(
                x[49:], np.convolve(y, np.ones(50) / 50, "valid"), color=color, lw=1.5
            )
            points = [
                (r["step"], r["val_classification"])
                for r in history
                if r["val_classification"] is not None
            ]
            bottom.plot(*zip(*points, strict=True), color=color, lw=1.3)
    save_plot(plt, fig, figures, "classification")

    fig, ax = plt.subplots(figsize=(10, 3.4))
    fig.subplots_adjust(left=0.12, right=0.67, top=0.75, bottom=0.22)
    fig.text(0.035, 0.87, "Paired AUROC gain", fontsize=17, weight="bold")
    fig.text(0.695, 0.78, "Gain and 95% interval", fontsize=11, weight="bold")
    ax.axvline(0, color=MUTED, ls="--", lw=1)
    if tuple(seeds) == REPLICATION:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=7))
    ax.set(
        yticks=range(4),
        yticklabels=["Mean", *(f"Seed {s}" for s in reversed(seeds))],
        ylim=(-0.55, 3.55),
        xlabel="Joint minus BCE",
    )
    ax.tick_params(length=0, pad=7)
    for i, k in enumerate(reversed(gains)):
        gain = gains[k]
        lo, hi = intervals[k]["ci"]
        color = INK if i == 0 else COLORS["joint"]
        ax.plot([lo, hi], [i, i], lw=2.5, color=color, solid_capstyle="round")
        ax.scatter(gain, i, s=80, color=color, marker="D" if i == 0 else "o", zorder=3)
        ax.text(
            1.045,
            i,
            f"{gain:+.4f}  [{lo:+.4f}, {hi:+.4f}]",
            transform=ax.get_yaxis_transform(),
            va="center",
            weight="bold" if i == 0 else "normal",
        )
    save_plot(plt, fig, figures, "gains")


def main():
    all_selected = {}
    for seeds, folder, figures in (
        (SEEDS, RESULTS, FIGURES),
        (REPLICATION, RESULTS / "replication", FIGURES / "replication"),
    ):
        epochs, steps = load(folder, seeds)
        stats = summarize(epochs, folder)
        output = table(*stats)
        (folder / "table.md").write_text(output)
        print(output)
        plots(epochs, steps, *stats, folder=folder, figures=figures)
        all_selected.update(stats[0])

    means = [
        mean(all_selected[s, m]["val_auroc"] for s in seed_ids(all_selected))
        for m in METHODS
    ]
    print(
        f"Six-seed means   BCE {means[0]:.4f}   Joint {means[1]:.4f}   Gain {means[1] - means[0]:+.4f}"
    )


if __name__ == "__main__":
    main()
