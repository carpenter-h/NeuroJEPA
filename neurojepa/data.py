"""Prepare Kernel recall trials from the pinned Cognitive Aging dataset."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DATASET = "KernelCo/cognitive-aging"
SPLITS = {"train": "train", "validation": "val", "test": "test"}
WAVELENGTHS = (690, 905)
MOMENTS = ("sum", "mean", "variance")
XYZ = [f"{end}_{axis}" for end in ("source", "detector") for axis in "xyz"]


REVISION = "b55fbdcbffc7705f3f2b5b2c32203c41f995fe65"
HZ, MAX_LENGTH = 5, 150
# Prahl decadic extinction coefficients (M^-1 cm^-1), HbO then HbR.
# 905 nm is halfway between the 904 and 906 nm entries.
EXTINCTION = np.array([[276.0, 2051.96], [1207.6, 768.62]])
PPF = 6.0


def check_splits(recordings):
    owners = {}
    seen = set()
    for rec in recordings:
        info = rec.info
        pid = str(info["participant_id"])
        split = SPLITS[info["split"]]
        if pid in {"", "nan", "None", "<NA>"} or owners.setdefault(pid, split) != split:
            raise ValueError(f"Missing or overlapping participant ID {pid}")
        if rec.id in seen or info["task"] != "recall":
            raise ValueError(f"Duplicate or non-recall recording {rec.id}")
        seen.add(rec.id)
    if set(owners.values()) != set(SPLITS.values()):
        raise ValueError("Need all three official splits")


def hemoglobin(counts, coords):
    """Return changes in µmol/L, with pairwise invalid samples left as NaN."""
    counts = np.array(counts, dtype=float, copy=True)
    valid = np.isfinite(counts).all(-1) & (counts > 0).all(-1)
    counts[~valid] = np.nan
    distance_cm = np.linalg.norm(coords[:, :3] - coords[:, 3:], axis=1) * 100
    if not np.all(np.isfinite(distance_cm) & (distance_cm > 0)):
        raise ValueError("Invalid optode separation")
    if (valid.sum(0) < 2).any():
        raise ValueError("Insufficient paired intensity samples")
    density = -np.log10(counts / np.nanmean(counts, axis=0))
    return (density @ np.linalg.inv(EXTINCTION).T) * (1e6 / (distance_cm * PPF))[
        None, :, None
    ]


def reference_error(counts, coords, hb, rate):
    """Check real 690/905 nm samples against MNE for each visit before z-scoring."""
    import mne
    from mne.preprocessing.nirs import beer_lambert_law, optical_density

    i = np.isfinite(hb[:, :, 0]).sum(0).argmax()
    valid = np.isfinite(hb[:, i, 0])
    info = mne.create_info(
        [f"S1_D1 {w}" for w in WAVELENGTHS], rate, "fnirs_cw_amplitude"
    )
    for ch, wave in zip(info["chs"], WAVELENGTHS):
        ch["loc"][3:9] = coords[i]
        ch["loc"][9] = wave
    raw = mne.io.RawArray(counts[valid, i].T.astype(float), info, verbose=False)
    expected = beer_lambert_law(optical_density(raw), ppf=PPF).get_data().T * 1e6
    # MNE uses 2.303 as ln(10).
    actual = hb[valid, i]
    np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=2e-4)
    return float(np.max(np.abs(actual - expected)))


def resample(times, hb, rate):
    """Linear interpolation at 5 Hz without bridging missing frames."""
    grid = times[0] + np.arange(int((times[-1] - times[0]) * HZ) + 1) / HZ
    right = np.searchsorted(times, grid).clip(1, len(times) - 1)
    left = right - 1
    dt = times[right] - times[left]
    weight = ((grid - times[left]) / dt)[:, None, None]
    values = hb[left] * (1 - weight) + hb[right] * weight
    values[dt > 1.5 / rate] = np.nan
    for index in (left, right):
        exact = np.abs(times[index] - grid) < 1e-9
        values[exact] = hb[index[exact]]
    mean = np.nanmean(values, axis=(0, 1))
    sd = np.nanstd(values, axis=(0, 1))
    if not np.all(np.isfinite(sd) & (sd > 0)):
        raise ValueError("Degenerate recording")
    return grid, ((values - mean) / sd).astype(np.float32)


def convert(signals):
    times = np.asarray(signals.time, dtype=float)
    rate = float(signals.sampling_rate)
    channels = signals.channels
    if (
        tuple(signals.wavelengths) != WAVELENGTHS
        or tuple(signals.moments) != MOMENTS
        or signals.data.shape != (len(times), len(channels), 2, 3)
        or len(times) < 2
        or not np.isfinite(times).all()
        or not (np.diff(times) > 0).all()
        or not 3.7 < rate < 4.9
        or not np.isclose(1 / np.median(np.diff(times)), rate, atol=0.03)
    ):
        raise ValueError("Unexpected Kernel signal layout or timestamps")
    coords = channels[XYZ].to_numpy(dtype=float) / 1000
    distance = np.linalg.norm(coords[:, :3] - coords[:, 3:], axis=1)
    inside = (distance >= 0.015) & (distance <= 0.040)
    counts = signals.data[..., 0]
    paired = (np.isfinite(counts) & (counts > 0)).all(-1)
    keep = inside & (paired.sum(0) >= 2)
    if not keep.any() or not np.isfinite(coords).all():
        raise ValueError("No valid geometry in meters")
    coords, counts = coords[keep], counts[:, keep]
    hb = hemoglobin(counts, coords)
    error = reference_error(counts, coords, hb, rate)
    grid, values = resample(times, hb, rate)
    qc = {
        "raw_channels": len(keep),
        "outside_distance": int((~inside).sum()),
        "unusable": int((inside & ~keep).sum()),
        "retained": len(coords),
        "missing_samples": int((~paired[:, keep]).sum()),
        "max_error_um": error,
        "min_distance_m": float(distance[keep].min()),
        "max_distance_m": float(distance[keep].max()),
    }
    return grid, values, coords.astype(np.float32), qc


def trials(events, grid, values):
    stop = -np.inf
    for event in sorted(events, key=lambda e: e.onset):
        if event.trial_type not in ("Load-2", "Load-4"):
            continue
        onset, duration = float(event.onset), float(event.duration)
        if (
            not np.isfinite([onset, duration]).all()
            or onset < stop - 1e-8
            or not 0 < duration <= MAX_LENGTH / HZ
        ):
            raise ValueError("Invalid, overlapping or >30 s recall trial")
        stop = onset + duration
        left, right = np.searchsorted(grid, [onset, stop])
        length = int(right - left)
        if not 0 < length <= MAX_LENGTH or onset < grid[0] or stop > grid[-1] + 1 / HZ:
            raise ValueError("Trial does not fit recording or encoder")
        x = np.full((values.shape[1] * 2, MAX_LENGTH), np.nan, np.float32)
        x[:, :length] = values[left:right].reshape(length, -1).T
        valid = np.isfinite(x[::2])
        if (valid.reshape(len(valid), -1, 10).sum(-1) >= 8).any(0).sum() < 2:
            raise ValueError("Need two valid time patches for JEPA")
        yield (
            x,
            {
                "onset": onset,
                "duration": duration,
                "length": length,
                "channels": len(valid),
                "missing": float(1 - valid[:, :length].mean()),
                "y": int(event.trial_type == "Load-4"),
            },
        )


EXPECTED = {"train": (1458, 145), "val": (318, 30)}


def check_counts(rows):
    for split, target in EXPECTED.items():
        people = [r["participant"] for r in rows if r["split"] == split]
        actual = len(people), len(set(people))
        if actual != target:
            raise ValueError(
                f"{split} trials and participants: {actual}, expected {target}"
            )


def prepare(out, cache_dir=None, limit_per_split=None):
    """By default discard each raw download after conversion. Never clear a user cache."""
    if cache_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            _prepare(out, Path(tmp), limit_per_split, discard=True)
    else:
        _prepare(out, cache_dir, limit_per_split, discard=False)


def downloads(records, limit, workers=6):
    """Overlap a bounded number of downloads while preserving official row order."""
    queued = dict.fromkeys(EXPECTED, 0)
    pending = []
    with ThreadPoolExecutor(workers) as pool:
        for rec in records:
            split = SPLITS[rec.info["split"]]
            if split not in queued or queued[split] == limit:
                continue
            queued[split] += 1
            pending.append((rec, pool.submit(rec.download)))
            if len(pending) == workers:
                first, paths = pending.pop(0)
                yield first, paths.result()
        for rec, paths in pending:
            yield rec, paths.result()


def _prepare(out, cache_dir, limit_per_split, *, discard):
    import kernel_open_datasets as kernel
    import mne

    if limit_per_split is not None and limit_per_split < 1:
        raise ValueError("Invalid recording limit")
    records = kernel.load_recordings(
        DATASET, task="recall", cache_dir=cache_dir, revision=REVISION
    )
    check_splits(records)
    ids = [r.id for r in records if SPLITS[r.info["split"]] in EXPECTED]
    events = records.events
    durations = (
        events[events.recording_id.isin(ids)]
        .query("trial_type in ['Load-2','Load-4']")
        .duration.to_numpy(float)
    )
    audit = {
        "n": len(durations),
        "max_seconds": float(durations.max()),
        "over_30": int((durations > 30).sum()),
    }
    print(audit, flush=True)
    if audit["over_30"] or not np.isfinite(durations).all():
        raise ValueError("Review trial duration audit before conversion")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("Use a fresh directory")
    counts = dict.fromkeys(EXPECTED, 0)
    rows, checks = [], []
    for rec, paths in downloads(records, limit_per_split):
        split = SPLITS[rec.info["split"]]
        signals = rec.load()
        if discard:
            for path in paths:
                path.unlink()
        grid, values, coords, qc = convert(signals)
        checks.append(qc)
        before = len(rows)
        for x, row in trials(signals.events.itertuples(), grid, values):
            name = f"{split}-{len(rows):05d}.npz"
            np.savez(out / name, x=x, coords=coords)
            rows.append(
                dict(
                    row,
                    path=name,
                    split=split,
                    participant=str(rec.info["participant_id"]),
                    recording=str(rec.id),
                    session=str(rec.info["session_id"]),
                )
            )
        if len(rows) == before:
            raise ValueError("No recall trials in recording")
        counts[split] += 1
        if len(checks) % 20 == 0:
            print(counts, flush=True)
    if limit_per_split is None and len(rows) != len(durations):
        raise ValueError("Incomplete trial conversion")
    if limit_per_split is None:
        check_counts(rows)
    qc = {
        k: sum(c[k] for c in checks)
        for k in (
            "raw_channels",
            "outside_distance",
            "unusable",
            "retained",
            "missing_samples",
        )
    }
    qc.update(
        max_error_um=max(c["max_error_um"] for c in checks),
        min_distance_m=min(c["min_distance_m"] for c in checks),
        max_distance_m=max(c["max_distance_m"] for c in checks),
    )
    summary = {
        s: {
            "recordings": counts[s],
            "participants": len({r["participant"] for r in rows if r["split"] == s}),
            "trials": sum(r["split"] == s for r in rows),
        }
        for s in counts
    }
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "loader": kernel.__version__,
        "mne": mne.__version__,
        "conversion_validated": True,
        "conversion": "sum MBLL, µmol/L, recording z-score",
        "ppf": PPF,
        "extinction": EXTINCTION.tolist(),
        "wavelengths_nm": WAVELENGTHS,
        "hz": HZ,
        "duration_audit": audit,
        "qc": qc,
        "summary": summary,
        "limit_per_split": limit_per_split,
        "recordings": rows,
    }
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps(manifest, allow_nan=False))
    tmp.replace(out / "manifest.json")
    print(summary, qc, flush=True)


class GeoDataset:
    def __init__(self, root, split):
        self.root = Path(root)
        manifest = json.loads((self.root / "manifest.json").read_text())
        if (
            manifest.get("conversion_validated") is not True
            or manifest.get("revision") != REVISION
        ):
            raise ValueError("Expected validated GeoNIRS data at the pinned revision")
        self.rows = []
        owners = {}
        for row in manifest["recordings"]:
            if owners.setdefault(row["participant"], row["split"]) != row["split"]:
                raise ValueError("Participant crosses splits")
            if row["split"] == split:
                self.rows.append(row)
        if not self.rows:
            raise ValueError("Empty split")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with np.load(self.root / row["path"]) as data:
            return dict(row, x=data["x"], coords=data["coords"])


def geo_collate(batch):
    import torch

    size = max(row["channels"] for row in batch)
    x = np.full((len(batch), 2 * size, MAX_LENGTH), np.nan, np.float32)
    coords = np.zeros((len(batch), size, 6), np.float32)
    for i, row in enumerate(batch):
        n = row["channels"]
        x[i, : 2 * n], coords[i, :n] = row["x"], row["coords"]
    fields = {
        k: torch.tensor([r[k] for r in batch], dtype=torch.float32)
        for k in ("y", "onset", "duration", "missing", "length", "channels")
    }
    return dict(
        fields,
        x=torch.from_numpy(x),
        coords=torch.from_numpy(coords),
        participant=[r["participant"] for r in batch],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cache-dir", type=Path, help="Keep raw recordings here for reuse"
    )
    parser.add_argument("--limit-per-split", type=int)
    prepare(**vars(parser.parse_args()))
