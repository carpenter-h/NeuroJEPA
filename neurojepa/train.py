"""Matched GeoNIRS experiments. All per-trial data stays on the training host."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import REVISION, GeoDataset, check_counts, geo_collate
from .metrics import metrics
from .model import GeoRecall, sigreg
from .protocol import BATCH, EPOCHS, METHODS, SEEDS, UPDATES, select, validate_at
from .weights import provenance


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    temp.replace(path)


def append(path, row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f, flush=True)


def gradient_norm(parameters, clip):
    """Measure the pre-update norm and optionally clip in place."""
    if clip is None:
        grads = [p.grad for p in parameters if p.grad is not None]
        return torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True).item()
    return torch.nn.utils.clip_grad_norm_(
        parameters, clip, error_if_nonfinite=True
    ).item()


def objective(bce, jepa, weight):
    return bce if jepa is None else bce + weight * jepa


def batches(rows, batch, seed=None):
    order = np.arange(len(rows))
    if seed is not None:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)
        order = sorted(order, key=lambda i: rows[i]["channels"] // 128)
    groups = [order[i : i + batch] for i in range(0, len(rows), batch)]
    if seed is not None:
        rng.shuffle(groups)
    return groups


def sample_channels(row, seed, limit=512):
    """Keep optode pairs together. All trials from one visit share a montage."""
    if row["channels"] <= limit:
        return row
    key = f"{seed}:{row['recording']}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest(), "big"))
    ids = np.sort(rng.choice(row["channels"], limit, replace=False))
    paired = row["x"].reshape(row["channels"], 2, -1)[ids]
    return dict(
        row, x=paired.reshape(2 * limit, -1), coords=row["coords"][ids], channels=limit
    )


def epoch_pass(
    model,
    dataset,
    cfg,
    epoch,
    optimizer=None,
    auxiliary=True,
    after_batch=None,
):
    training = optimizer is not None
    auxiliary = auxiliary and cfg["method"] == "joint"
    model.train(training)
    seed = cfg["seed"] * 10000 + epoch if training else 0
    masks = torch.Generator().manual_seed(seed)
    groups = batches(dataset.rows, cfg["batch"], seed if training else None)
    device = next(model.parameters()).device
    labels, logits, norms = [], [], []
    reg_weight = cfg["sigreg_weight"] if auxiliary else 0
    if reg_weight:
        projections = torch.Generator(device=device).manual_seed(seed)
        reg_sum = 0.0
    aux_sum = hidden = 0

    def tensors(indices):
        batch = geo_collate(
            [
                sample_channels(dataset[int(idx)], seed, cfg["max_pairs"])
                for idx in indices
            ]
        )
        return tuple(batch[k].to(device).float() for k in ("x", "coords", "y"))

    if not training and not hasattr(dataset, "cache"):
        dataset.cache = [tensors(indices) for indices in groups]
    for i, indices in enumerate(groups):
        x, coords, y = tensors(indices) if training else dataset.cache[i]
        if training:
            optimizer.zero_grad(set_to_none=True)
            # Keep full-view dropout paired even though JEPA consumes extra RNG draws.
            torch.manual_seed(seed * 100000 + i)
        with (
            torch.set_grad_enabled(training),
            torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ),
        ):
            out = model(x, coords, y, generator=masks, auxiliary=auxiliary)
            loss = objective(out["bce"], out["jepa"], cfg["lambda"])
            if out["jepa"] is not None:
                count = int(out["hidden"].sum())
                hidden += count
                aux_sum += count * out["jepa"].item()
        if reg_weight:
            with torch.set_grad_enabled(training):
                reg = sigreg(out["features"][out["valid"]], generator=projections)
                loss = loss + reg_weight * reg
                reg_sum += reg.item() * len(indices)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite objective")
        if training:
            loss.backward()
            norms.append(gradient_norm(model.parameters(), cfg["clip"]))
            optimizer.step()
            if auxiliary:
                model.update_teacher()
        valid = out["valid"]
        logits.extend(out["logits"].float().detach().cpu().tolist())
        labels.extend(y.reshape(-1).cpu().tolist())
        if training:
            step = (epoch - 1) * len(groups) + i + 1
            row = {
                "epoch": epoch,
                "batch": i,
                "step": step,
                "split": "train",
                "n": len(indices),
                "loss": loss.item(),
                "classification": out["bce"].item(),
                "grad_norm": norms[-1],
                "lr": optimizer.param_groups[0]["lr"],
                "valid": int(valid.sum()),
                "hidden": int(out["hidden"].sum()),
            }
            if reg_weight:
                row["sigreg"] = reg.item()
                del reg
            if hidden:
                row["jepa"] = out["jepa"].item()
        del out, loss
        if training and after_batch is not None:
            after_batch(row)
    result = metrics(labels, logits)
    if hidden:
        result["jepa"] = aux_sum / hidden
    result["loss"] = objective(
        result["classification"], result.get("jepa"), cfg["lambda"]
    )
    if reg_weight:
        result["sigreg"] = reg_sum / len(labels)
        result["loss"] += reg_weight * result["sigreg"]
    if training:
        result["grad_norm"] = float(np.mean(norms))
    return result, np.asarray(logits)


def fit(
    root, weights, train, val, seed, method, device, smoke=False, *, every_ten=False
):
    root.mkdir()
    joint = method == "joint"
    updates = (len(train) + BATCH - 1) // BATCH
    if not smoke and updates != UPDATES:
        raise ValueError("Expected 183 updates per epoch")
    cfg = {
        "method": method,
        "seed": seed,
        "epochs": 2 if smoke else EPOCHS,
        "updates": updates,
        "every_ten": every_ten,
        "batch": BATCH,
        "max_pairs": 32 if smoke else 512,
        "lr": 3e-5,
        "weight_decay": 0.01,
        "clip": 1.0,
        "lambda": 1.0 if joint else 0.0,
        "sigreg_weight": 0.01 if joint else 0.0,
        "data_revision": REVISION,
        "weights": provenance(),
        "smoke": smoke,
        "torch": torch.__version__,
        "precision": "bf16" if device == "cuda" else "fp32",
    }
    save(root / "config.json", cfg)
    torch.manual_seed(seed)
    model = GeoRecall(weights, joint).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    history = []

    def validate(row):
        if validate_at(
            method, row["epoch"], row["batch"] + 1, updates, every_ten=every_ten
        ):
            scores, _ = epoch_pass(model, val, cfg, row["epoch"])
            model.train()
            row["val"] = {
                k: v for k, v in scores.items() if isinstance(v, (int, float))
            }
            if row["batch"] + 1 == updates:
                history.append(
                    {
                        "epoch": row["epoch"],
                        "step": row["step"],
                        "val_auroc": scores["auroc"],
                        "val": row["val"],
                    }
                )
        append(root / "steps.jsonl", row)

    for epoch in range(1, cfg["epochs"] + 1):
        tr, _ = epoch_pass(model, train, cfg, epoch, optimizer, after_batch=validate)
        if len(history) != epoch:
            raise RuntimeError("Missing epoch-end validation")
        current = history[-1]
        append(root / "epochs.jsonl", dict(current, train=tr))
        if select(history, updates) is current:
            torch.save(
                {
                    "student": model.student.state_dict(),
                    "classifier": model.classifier.state_dict(),
                },
                root / "best.tmp",
            )
            (root / "best.tmp").replace(root / "best.pt")
            save(root / "selected.json", current)
        print(
            f"{seed} {method} epoch {epoch} validation AUROC {current['val_auroc']:.4f}",
            flush=True,
        )


def reload_best(root, weights, val, device, seed, method, smoke):
    cfg = json.loads((root / "config.json").read_text())
    history = [
        json.loads(line) for line in (root / "epochs.jsonl").read_text().splitlines()
    ]
    epochs = 2 if smoke else EPOCHS
    updates = cfg["updates"] if smoke else UPDATES
    if (cfg["seed"], cfg["method"], cfg["smoke"]) != (seed, method, smoke) or [
        (r["epoch"], r["step"]) for r in history
    ] != [(i, i * updates) for i in range(1, epochs + 1)]:
        raise ValueError(f"Incomplete or mismatched run in {root}")
    best = select(history, updates)
    selected = json.loads((root / "selected.json").read_text())
    if any(selected[k] != best[k] for k in ("epoch", "step", "val", "val_auroc")):
        raise ValueError("Selected epoch disagrees with epoch log")
    model = GeoRecall(weights, False).to(device)
    state = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
    model.student.load_state_dict(state["student"])
    model.classifier.load_state_dict(state["classifier"])
    result, logits = epoch_pass(model, val, cfg, best["epoch"], auxiliary=False)
    if result["auroc"] != best["val_auroc"]:
        raise ValueError(f"Reloaded AUROC disagrees with epoch log in {root}")
    save(root / "roc.json", result["roc"])
    return {"epoch": best["epoch"], "auroc": result["auroc"]}, logits


def evaluate(out, weights, val, device, seeds, smoke):
    from .metrics import paired

    pairs, rows = [], []
    for seed in seeds:
        row = {"seed": seed}
        pair = []
        for method in METHODS:
            row[method], logits = reload_best(
                out / f"{seed}-{method}", weights, val, device, seed, method, smoke
            )
            pair.append(logits)
        row["gain"] = row["joint"]["auroc"] - row["bce"]["auroc"]
        pairs.append(pair)
        rows.append(row)

    summary = {"smoke": smoke, "seeds": rows}
    if not smoke:
        summary["pooled"] = paired(val.rows, pairs)
        for row, pair in zip(rows, pairs, strict=True):
            row["ci"] = paired(val.rows, [pair])["ci"]
        summary["means"] = {
            m: float(np.mean([r[m]["auroc"] for r in rows])) for m in METHODS
        }
    save(out / "evaluation.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


def run(
    data, weights, out, smoke=False, evaluate_only=False, seeds=SEEDS, every_ten=False
):
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("Provide unique nonnegative seeds")
    torch.backends.mha.set_fastpath_enabled(False)
    train, val = GeoDataset(data, "train"), GeoDataset(data, "val")
    if smoke:
        if len(train) != 6 or len(val) != 6:
            raise ValueError("Use --limit-per-split 1 for a smoke run")
        seeds, device = seeds[:1], "cpu"
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        check_counts(train.rows + val.rows)
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(
            including_emulation=False
        ):
            raise RuntimeError("Full training and evaluation require a BF16 CUDA GPU")
        device = "cuda"
    if not evaluate_only:
        out.mkdir(parents=True, exist_ok=False)
        for seed in seeds:
            for method in METHODS:
                fit(
                    out / f"{seed}-{method}",
                    weights,
                    train,
                    val,
                    seed,
                    method,
                    device,
                    smoke,
                    every_ten=every_ten,
                )
    return evaluate(out, weights, val, device, seeds, smoke)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "weights", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--evaluate-only", action="store_true", help="Reload existing fits"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Two CPU epochs per method on one visit per split",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument(
        "--every-ten",
        action="store_true",
        help="Validate both methods every tenth update and at each epoch end",
    )
    run(**vars(parser.parse_args()))
