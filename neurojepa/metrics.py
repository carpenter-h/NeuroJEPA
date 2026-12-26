"""Aggregate binary metrics and paired participant bootstrap. Run on the data host."""

import numpy as np
from scipy.special import expit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve


def metrics(labels, logits):
    y, a = np.asarray(labels, dtype=int), np.asarray(logits, dtype=float)
    if set(y) != {0, 1} or not np.isfinite(a).all() or a.shape != y.shape:
        raise ValueError("Need finite scores and both classes")
    p = expit(a)
    fpr, tpr, _ = roc_curve(y, a)
    bins = np.minimum((10 * p).astype(int), 9)
    calibration = []
    for i in np.unique(bins):
        take = bins == i
        calibration.append(
            [float(p[take].mean()), float(y[take].mean()), int(take.sum())]
        )
    return {
        "n": len(y),
        "classification": float(np.mean(np.logaddexp(0, a) - y * a)),
        "auroc": float(roc_auc_score(y, a)),
        "balanced_accuracy": float(balanced_accuracy_score(y, a >= 0)),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": sum(abs(x - z) * n for x, z, n in calibration) / len(y),
        "calibration": calibration,
        "roc": np.column_stack([fpr, tpr]).tolist(),
    }


def paired(rows, pairs, draws=10000):
    """Average seed deltas with identical resampled participants in every arm.

    Precompute positive-negative wins by participant pair. A bootstrap draw
    weights each cell by the multiplicities of both participant IDs.
    """
    participants, g = np.unique([r["participant"] for r in rows], return_inverse=True)
    n = len(participants)
    y = np.array([r["y"] for r in rows], dtype=bool)
    pos, neg = g[y], g[~y]
    cells = pos[:, None] * n + neg

    def wins(scores):
        a = np.asarray(scores)
        if a.shape != y.shape or not np.isfinite(a).all():
            raise ValueError("Mismatched predictions")
        diff = a[y, None] - a[None, ~y]
        return np.bincount(
            cells.ravel(), ((diff > 0) + 0.5 * (diff == 0)).ravel(), minlength=n * n
        ).reshape(n, n)

    change = np.mean([wins(j) - wins(b) for b, j in pairs], axis=0)
    counts = np.random.default_rng(10).multinomial(n, np.full(n, 1 / n), size=draws)
    denom = counts[:, pos].sum(1) * counts[:, neg].sum(1)
    good = denom > 0
    if not good.any():
        raise ValueError("No draws with both classes")
    sample = ((counts @ change) * counts).sum(1)[good] / denom[good]
    return {
        "delta": float(change.sum() / (len(pos) * len(neg))),
        "ci": np.quantile(sample, [0.025, 0.975]).tolist(),
        "participants": n,
        "draws": len(sample),
    }
