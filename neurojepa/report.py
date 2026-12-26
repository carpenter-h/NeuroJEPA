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
    blocks = len(seeds) // 3
    if blocks == 2:
        height = height * 2 - 1.0
    fig, axes = plt.subplots(
        rows * blocks, 3, figsize=(12, height), squeeze=False, sharey="row"
    )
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
    for ax, s in zip(axes[::rows].flat, seeds, strict=True):
        ax.set_title(f"Seed {s}", loc="left", fontsize=12, fontweight="bold", pad=10)
    for ax in axes.flat:
        ax.grid(axis="y", color="#dde5ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
    return fig, axes


def save_plot(plt, fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=160, metadata={"Software": None})
    plt.close(fig)


def plots(epochs, steps, selected, gains, intervals, *, curves, figures=FIGURES):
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
    for ax, seed in zip(axes.flat, seeds, strict=True):
        ax.set(
            xticks=[1, 5, 9, 13, 17],
            xlabel="Epoch" if ax.get_subplotspec().is_last_row() else "",
            ylim=(0.44, 0.80),
        )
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

    fig, axes = panel(plt, seeds, "Validation ROC curves", 1, 5.06)
    for ax in axes[:, 0]:
        ax.set_ylabel("True positive rate")
    for ax, seed in zip(axes.flat, seeds, strict=True):
        ticks = np.linspace(0, 1, 6)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1),
            xticks=ticks,
            yticks=ticks,
            xlabel="False positive rate" if ax.get_subplotspec().is_last_row() else "",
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
    for top, bottom in zip(axes[::2, 0], axes[1::2, 0], strict=True):
        top.set_ylabel("Training  ·  50-update mean")
        top.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7])
        bottom.set_ylabel("Validation")
    for i, seed in enumerate(seeds):
        block, col = divmod(i, 3)
        top, bottom = axes[block * 2 : block * 2 + 2, col]
        for ax in (top, bottom):
            ax.set(xticks=[1, 1000, 2000, 3111], xlim=(1, EPOCHS * UPDATES))
        top.tick_params(labelbottom=False)
        if bottom.get_subplotspec().is_last_row():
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
    if len(seeds) == 6:
        for row in (0, 1):
            limits = [ax.get_ylim() for ax in axes[row::2, 0]]
            for ax in axes[row::2, 0]:
                ax.set_ylim(min(a for a, _ in limits), max(b for _, b in limits))
    save_plot(plt, fig, figures, "classification")

    fig, ax = plt.subplots(figsize=(10, 3.4 if len(seeds) == 3 else 5.5))
    fig.subplots_adjust(left=0.12, right=0.67, top=0.75, bottom=0.22)
    fig.text(0.035, 0.87, "Paired AUROC gain", fontsize=17, weight="bold")
    fig.text(0.695, 0.78, "Gain and 95% interval", fontsize=11, weight="bold")
    ax.axvline(0, color=MUTED, ls="--", lw=1)
    if tuple(seeds) == REPLICATION:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=7))
    ax.set(
        yticks=range(len(seeds) + 1),
        yticklabels=["Mean", *(f"Seed {s}" for s in reversed(seeds))],
        ylim=(-0.55, len(seeds) + 0.55),
        xlabel="Joint minus BCE",
    )
    ax.tick_params(length=0, pad=7)
    for i, k in enumerate(reversed(gains)):
        gain = gains[k]
        color = INK if i == 0 else COLORS["joint"]
        lo, hi = intervals[k]["ci"]
        label = f"{gain:+.4f}  [{lo:+.4f}, {hi:+.4f}]"
        ax.plot([lo, hi], [i, i], lw=2.5, color=color, solid_capstyle="round")
        ax.scatter(gain, i, s=80, color=color, marker="D" if i == 0 else "o", zorder=3)
        ax.text(
            1.045,
            i,
            label,
            transform=ax.get_yaxis_transform(),
            va="center",
            weight="bold" if i == 0 else "normal",
        )
    save_plot(plt, fig, figures, "gains")


def mean_roc(curves, method):
    """Average TPR at shared FPRs, preserving both ends of vertical segments."""
    import numpy as np

    grid = np.unique([x for curve in curves.values() for x, _ in curve])
    values = []
    for seed in seed_ids(curves):
        curve = curves[seed, method]
        x, y = np.asarray(curve).T
        # Interpolate within sloped edges and restore both limits at each knot.
        tpr = np.repeat(np.interp(grid, x, y), 2)
        knots, first, counts = np.unique(x, return_index=True, return_counts=True)
        slots = np.searchsorted(grid, knots) * 2
        tpr[slots] = y[first]
        tpr[slots + 1] = y[first + counts - 1]
        values.append(tpr)
    return np.repeat(grid, 2), np.mean(values, axis=0)


def mean_series(epochs, steps, curves, method):
    import numpy as np

    keys = [(s, method) for s in seed_ids(steps)]
    auroc = np.mean([[r["val_auroc"] for r in epochs[k]] for k in keys], axis=0)
    train = np.mean([[r["classification"] for r in steps[k]] for k in keys], axis=0)
    train = np.convolve(train, np.ones(50) / 50, "valid")
    # Compare exactly the same updates across seeds and methods.
    updates = [
        r["step"]
        for r in steps[keys[0]]
        if validate_at(
            method, r["epoch"], (r["step"] - 1) % UPDATES + 1, every_ten=True
        )
    ]
    val = np.mean(
        [[steps[k][i - 1]["val_classification"] for i in updates] for k in keys], axis=0
    )
    return {
        "auroc": (np.arange(1, EPOCHS + 1), auroc),
        "roc": mean_roc(curves, method),
        "training": (np.arange(50, len(train) + 50), train),
        "validation": (np.array(updates), val),
    }


def overview(epochs, steps, selected, curves, folder, figures):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.1))
    fig.subplots_adjust(
        left=0.085, right=0.975, top=0.805, bottom=0.105, wspace=0.23, hspace=0.51
    )
    fig.text(0.04, 0.937, "Six-seed averages", size=20, weight="bold")
    fig.text(
        0.04,
        0.893,
        "Seeds 42–47   ·   318 validation trials   ·   30 participants",
        color=MUTED,
        size=11,
    )
    fig.text(0.67, 0.938, "BCE", color=COLORS["bce"], weight="bold", size=12)
    fig.text(
        0.765,
        0.938,
        "BCE + JEPA + SIGReg",
        color=COLORS["joint"],
        weight="bold",
        size=12,
    )
    fields = [
        ("auroc", "Validation AUROC", "Epoch", [1, 5, 9, 13, 17]),
        ("roc", "ROC at selected epochs", "False positive rate", np.linspace(0, 1, 6)),
        (
            "training",
            "Training BCE  ·  50-update mean",
            "Optimizer update",
            [1, 1000, 2000, 3111],
        ),
        (
            "validation",
            "Validation BCE  ·  matched updates",
            "Optimizer update",
            [1, 1000, 2000, 3111],
        ),
    ]
    series = {m: mean_series(epochs, steps, curves, m) for m in METHODS}
    for ax, (field, title, xlabel, ticks) in zip(axes.flat, fields, strict=True):
        ax.set_title(title, loc="left", pad=12, fontsize=13, weight="bold")
        ax.set(xlabel=xlabel, xticks=ticks, xlim=(ticks[0], ticks[-1]))
        ax.grid(axis="y", color="#dde5ed")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        if field == "roc":
            ax.set(ylim=(0, 1), ylabel="True positive rate")
            ax.plot([0, 1], [0, 1], ls="--", lw=1.2, color="#8a99a8")
        for i, m in enumerate(METHODS):
            x, y = series[m][field]
            ax.plot(
                x,
                y,
                color=COLORS[m],
                lw=2 if field in ("roc", "auroc") else 1.6,
                marker="o" if field == "auroc" else None,
                ms=4,
                clip_on=False,
            )
            if field == "roc":
                auc = mean(selected[s, m]["val_auroc"] for s in seed_ids(selected))
                if not isclose(np.trapezoid(y, x), auc, abs_tol=1e-12, rel_tol=0):
                    raise ValueError("Average ROC disagrees with mean AUROC")
                ax.text(
                    0.97,
                    0.17 - 0.11 * i,
                    f"AUC {auc:.4f}",
                    color=COLORS[m],
                    ha="right",
                    weight="bold",
                )
        with (folder / f"mean_{field}.csv").open("w") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(
                [{"roc": "fpr", "auroc": "epoch"}.get(field, "step"), *METHODS]
            )
            if not np.array_equal(series["bce"][field][0], series["joint"][field][0]):
                raise ValueError("Mean curves require a common grid")
            writer.writerows(
                zip(x, *(series[m][field][1] for m in METHODS), strict=True)
            )
    fig.text(
        0.085,
        0.02,
        "The ROC curves use each seed’s best epoch. Validation loss uses the 323 updates shared by all twelve runs.",
        size=10,
        color=MUTED,
    )
    save_plot(plt, fig, figures, "overview")


def combined(epochs, steps, curves, intervals):
    seeds = seed_ids(epochs)
    selected = {k: select(rows) for k, rows in epochs.items()}
    gains = {
        str(s): selected[s, "joint"]["val_auroc"] - selected[s, "bce"]["val_auroc"]
        for s in seeds
    }
    gains["mean"] = mean(gains.values())
    folder, figures = RESULTS / "all", FIGURES / "all"
    folder.mkdir(exist_ok=True)
    pooled = json.loads((folder / "bootstrap.json").read_text())
    if (
        pooled["seeds"] != seeds
        or pooled["participants"] != 30
        or pooled["draws"] != 10000
        or pooled["seed"] != 10
        or not isclose(pooled["delta"], gains["mean"], rel_tol=0, abs_tol=1e-12)
        or not -1 <= pooled["ci"][0] <= pooled["ci"][1] <= 1
    ):
        raise ValueError("Combined bootstrap does not match the six-seed comparison")
    intervals = {**intervals, "mean": pooled}
    output = table(selected, gains, intervals)
    (folder / "table.md").write_text(output)
    print(output)
    with (folder / "selected.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "seed",
                "bce_epoch",
                "bce_auroc",
                "joint_epoch",
                "joint_auroc",
                "gain",
                "bce_classification",
                "joint_classification",
            ]
        )
        for s in seeds:
            a, b = (selected[s, m] for m in METHODS)
            writer.writerow(
                [
                    s,
                    a["epoch"],
                    a["val_auroc"],
                    b["epoch"],
                    b["val_auroc"],
                    gains[str(s)],
                    a["val_classification"],
                    b["val_classification"],
                ]
            )
        writer.writerow(
            [
                "mean",
                "",
                mean(selected[s, "bce"]["val_auroc"] for s in seeds),
                "",
                mean(selected[s, "joint"]["val_auroc"] for s in seeds),
                gains["mean"],
                *(
                    mean(selected[s, m]["val_classification"] for s in seeds)
                    for m in METHODS
                ),
            ]
        )
    plots(epochs, steps, selected, gains, intervals, curves=curves, figures=figures)
    overview(epochs, steps, selected, curves, folder, figures)


def main():
    all_epochs, all_steps, all_curves, intervals = {}, {}, {}, {}
    for seeds, folder, figures in (
        (SEEDS, RESULTS, FIGURES),
        (REPLICATION, RESULTS / "replication", FIGURES / "replication"),
    ):
        epochs, steps = load(folder, seeds)
        stats = summarize(epochs, folder)
        curves = load_roc(stats[0], folder)
        output = table(*stats)
        (folder / "table.md").write_text(output)
        print(output)
        plots(epochs, steps, *stats, curves=curves, figures=figures)
        all_epochs.update(epochs)
        all_steps.update(steps)
        all_curves.update(curves)
        intervals.update({str(s): stats[2][str(s)] for s in seeds})
    combined(all_epochs, all_steps, all_curves, intervals)


if __name__ == "__main__":
    main()
