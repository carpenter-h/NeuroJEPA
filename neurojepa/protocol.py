"""Shared selection and validation rules for training and offline analysis."""

from math import isfinite

SEEDS = (42, 43, 44)
METHODS = ("bce", "joint")
EPOCHS = 17
BATCH = 8
UPDATES = 183


def validate_at(method, epoch, update, last=UPDATES):
    """Update numbers start at one and reset each epoch."""
    return method == "bce" or epoch == 1 or update % 10 == 0 or update == last


def select(history, updates=UPDATES):
    """Take only complete epoch ends in the common window, keeping the first tie."""
    best = None
    for row in history:
        if not 1 <= row["epoch"] <= EPOCHS or row["step"] != row["epoch"] * updates:
            continue
        score = row["val_auroc"]
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid epoch-end AUROC")
        if best is None or (score, -row["epoch"]) > (best["val_auroc"], -best["epoch"]):
            best = row
    if best is None:
        raise ValueError("No complete epoch in the selection window")
    return best
