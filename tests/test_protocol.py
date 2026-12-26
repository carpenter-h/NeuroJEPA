"""Selection, matched validation, and checkpoint safeguards."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from neurojepa.data import check_counts
from neurojepa.protocol import (
    EPOCHS,
    METHODS,
    REPLICATION,
    SEEDS,
    UPDATES,
    select,
    validate_at,
)
from neurojepa.report import load, load_roc, mean_series, summarize, table
from neurojepa.train import evaluate, fit, reload_best


class ProtocolTests(unittest.TestCase):
    def test_cadence_resets_each_epoch(self):
        def scheduled(method, epoch):
            return [i for i in range(1, 184) if validate_at(method, epoch, i)]

        for e in range(1, 18):
            self.assertEqual(scheduled("bce", e), list(range(1, 184)))
            expected = list(range(1, 184)) if e == 1 else [*range(10, 181, 10), 183]
            self.assertEqual(scheduled("joint", e), expected)
            for method in ("bce", "joint"):
                self.assertEqual(
                    [
                        i
                        for i in range(1, 184)
                        if validate_at(method, e, i, every_ten=True)
                    ],
                    [*range(10, 181, 10), 183],
                )
        self.assertEqual((EPOCHS, UPDATES), (17, 183))

    def test_earliest_tie_ignores_mid_epoch_and_late_peaks(self):
        history = [
            {"epoch": 18, "step": 3294, "val_auroc": 0.98},
            {"epoch": 3, "step": 549, "val_auroc": 0.7},
            {"epoch": 2, "step": 365, "val_auroc": 0.99},
            {"epoch": 2, "step": 366, "val_auroc": 0.7},
        ]
        self.assertEqual(select(history)["epoch"], 2)
        with self.assertRaises(ValueError):
            select(history[:1])

    def test_full_counts(self):
        rows = [
            {"split": s, "participant": (s, i % n)}
            for s, size, n in [("train", 1458, 145), ("val", 318, 30)]
            for i in range(size)
        ]
        check_counts(rows)
        with self.assertRaises(ValueError):
            check_counts(rows[:-1])
        for row in rows:
            if row["split"] == "val":
                row["participant"] = 1
        with self.assertRaises(ValueError):
            check_counts(rows)

    def test_validation_curves_match_all_six_selections(self):
        epochs, _ = load()
        selected, _, _ = summarize(epochs)
        curves = load_roc(selected)
        self.assertEqual(len(curves), 6)
        for key, points in curves.items():
            # There are 159 trials in each class. Count correctly ranked
            # positive-negative pairs, giving tied scores half credit.
            counts = np.asarray(points) * 159
            np.testing.assert_allclose(counts, np.rint(counts), atol=1e-10)
            fp, tp = np.rint(counts).T
            wins = (np.diff(fp) * (tp[:-1] + tp[1:]) / 2).sum()
            self.assertAlmostEqual(wins / 159**2, selected[key]["val_auroc"], places=12)
        selected[42, "joint"]["epoch"] += 1
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            load_roc(selected)

    def test_reference_selection_and_intervals(self):
        epochs, steps = load()
        selected, gains, intervals = summarize(epochs)
        for key, epoch, score in [
            ((42, "bce"), 10, 0.6733),
            ((42, "joint"), 15, 0.7691),
            ((43, "bce"), 8, 0.6935),
            ((43, "joint"), 14, 0.7289),
            ((44, "bce"), 7, 0.6640),
            ((44, "joint"), 5, 0.6683),
        ]:
            self.assertEqual(selected[key]["epoch"], epoch)
            self.assertEqual(round(selected[key]["val_auroc"], 4), score)
            self.assertEqual(len(steps[key]), 3111)
            self.assertEqual(sum(r["n"] for r in steps[key]), 1458 * 17)
        self.assertEqual(round(gains["mean"], 4), 0.0452)
        self.assertEqual(
            [round(x, 4) for x in intervals["mean"]["ci"]], [0.0074, 0.0816]
        )
        self.assertEqual(
            table(selected, gains, intervals), Path("results/table.md").read_text()
        )

    def test_replication_scores_and_loss_schedule(self):
        folder = Path("results/replication")
        epochs, steps = load(folder, REPLICATION)
        selected, gains, intervals = summarize(epochs, folder)
        self.assertEqual(len(load_roc(selected, folder)), 6)
        for seed, method, epoch, auc in [
            (45, "bce", 4, 0.6624),
            (45, "joint", 10, 0.7335),
            (46, "bce", 17, 0.6797),
            (46, "joint", 12, 0.7441),
            (47, "bce", 14, 0.6994),
            (47, "joint", 15, 0.7436),
        ]:
            best = selected[seed, method]
            self.assertEqual((best["epoch"], round(best["val_auroc"], 4)), (epoch, auc))
            rows = steps[seed, method]
            self.assertEqual(sum(r["n"] for r in rows), 1458 * 17)
            validated = [r for r in rows if r["val_loss"] is not None]
            self.assertEqual(len(validated), 17 * 19)
            for r in validated:
                self.assertTrue(
                    np.isfinite([r["val_classification"], r["val_loss"]]).all()
                )
                if method == "bce":
                    self.assertEqual(r["val_loss"], r["val_classification"])
                else:
                    self.assertGreater(r["val_loss"], r["val_classification"])
        self.assertEqual(round(gains["mean"], 4), 0.0599)
        self.assertEqual(
            [round(x, 4) for x in intervals["mean"]["ci"]], [0.0140, 0.1033]
        )
        self.assertEqual(
            table(selected, gains, intervals), (folder / "table.md").read_text()
        )

    def test_six_seed_average_curves_and_shared_updates(self):
        epochs, steps, curves, selected = {}, {}, {}, {}
        for seeds, path in [
            (SEEDS, Path("results")),
            (REPLICATION, Path("results/replication")),
        ]:
            e, s = load(path, seeds)
            best, _, _ = summarize(e, path)
            epochs.update(e)
            steps.update(s)
            curves.update(load_roc(best, path))
            selected.update(best)
        self.assertEqual(len(selected), 12)
        expected_steps = [
            183 * e + j for e in range(17) for j in [*range(10, 181, 10), 183]
        ]
        for m in METHODS:
            series = mean_series(epochs, steps, curves, m)
            x, y = series["roc"]
            self.assertTrue(np.all(np.diff(x) >= 0))
            self.assertTrue(np.all(np.diff(y) >= -1e-14))
            auc = np.mean([selected[s, m]["val_auroc"] for s in range(42, 48)])
            self.assertAlmostEqual(np.trapezoid(y, x), auc, places=12)
            updates, loss = series["validation"]
            np.testing.assert_array_equal(updates, expected_steps)
            np.testing.assert_allclose(
                loss,
                [
                    np.mean(
                        [
                            steps[s, m][step - 1]["val_classification"]
                            for s in range(42, 48)
                        ]
                    )
                    for step in expected_steps
                ],
            )
            self.assertEqual(len(series["training"][1]), 3062)
            self.assertEqual(len(series["auroc"][1]), 17)
        with Path("results/all/selected.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(
            [r["seed"] for r in rows], ["42", "43", "44", "45", "46", "47", "mean"]
        )
        for field in (
            "bce_auroc",
            "joint_auroc",
            "gain",
            "bce_classification",
            "joint_classification",
        ):
            self.assertAlmostEqual(
                float(rows[-1][field]),
                np.mean([float(r[field]) for r in rows[:-1]]),
                places=12,
            )
        self.assertEqual(round(float(rows[-1]["gain"]), 4), 0.0525)

    def test_six_seed_participant_interval(self):
        pooled = json.loads(Path("results/all/bootstrap.json").read_text())
        self.assertEqual(pooled["seeds"], list(SEEDS + REPLICATION))
        self.assertEqual(
            (pooled["participants"], pooled["draws"], pooled["seed"]), (30, 10000, 10)
        )
        with Path("results/all/selected.csv").open() as f:
            scores = list(csv.DictReader(f))[:-1]
        self.assertAlmostEqual(
            pooled["delta"], np.mean([float(row["gain"]) for row in scores]), places=12
        )
        self.assertEqual([round(x, 4) for x in pooled["ci"]], [0.0117, 0.0911])
        self.assertIn("[+0.0117, +0.0911]", Path("results/all/table.md").read_text())

    def test_six_reload_results_feed_one_paired_bootstrap(self):
        rows = [{"participant": i, "y": label} for i in range(30) for label in (0, 1)]

        def reload(root, weights, val, device, seed, method, smoke):
            # Only the first joint seed discriminates. The remaining scores tie.
            good = method == "joint" and seed == 42
            return {"auroc": 1.0 if good else 0.5}, [
                r["y"] if good else 0 for r in rows
            ]

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("neurojepa.train.reload_best", side_effect=reload) as loads,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = evaluate(
                Path(tmp), None, SimpleNamespace(rows=rows), "cpu", (42, 43, 44), False
            )
            self.assertEqual(loads.call_count, 6)
            self.assertEqual([r["gain"] for r in result["seeds"]], [0.5, 0, 0])
            self.assertEqual(result["pooled"]["draws"], 10000)
            self.assertAlmostEqual(result["pooled"]["delta"], 1 / 6)
            for bound in result["pooled"]["ci"]:
                self.assertAlmostEqual(bound, 1 / 6)

    def test_fit_stops_at_17_and_reloads_the_first_best(self):
        # Replace expensive forward passes only. Run the trainer's real callback,
        # logging, epoch selection and on-disk weight round trip.
        class Tiny(nn.Module):
            def __init__(self, weights, joint):
                super().__init__()
                self.student = nn.Linear(1, 1, bias=False)
                self.classifier = nn.Linear(1, 1, bias=False)

        def fake_pass(
            model, data, cfg, epoch, optimizer=None, auxiliary=True, after_batch=None
        ):
            if optimizer is not None:
                for batch in range(183):
                    model.student.weight.data.fill_(epoch)
                    model.classifier.weight.data.fill_(batch)
                    after_batch(
                        {
                            "epoch": epoch,
                            "batch": batch,
                            "step": 183 * (epoch - 1) + batch + 1,
                        }
                    )
                return {}, None
            # A mid-epoch maximum, followed by tied end scores in epochs 2 and 3.
            score = (
                1.0
                if model.classifier.weight.item() != 182
                else (0.8 if model.student.weight.item() in (2, 3) else 0.6)
            )
            return {"auroc": score, "roc": [[0, 0], [1, 1]]}, None

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("neurojepa.train.GeoRecall", Tiny),
            patch("neurojepa.train.epoch_pass", fake_pass),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(tmp) / "fit"
            fit(root, None, range(1458), None, 42, "joint", "cpu")
            self.assertEqual(len((root / "steps.jsonl").read_text().splitlines()), 3111)
            self.assertEqual(len((root / "epochs.jsonl").read_text().splitlines()), 17)
            args = (root, None, None, "cpu", 42, "joint", False)
            result, _ = reload_best(*args)
            self.assertEqual(result, {"epoch": 2, "auroc": 0.8})
            state = torch.load(root / "best.pt", weights_only=True)
            self.assertEqual(set(state), {"student", "classifier"})
            self.assertEqual(state["student"]["weight"].item(), 2)
            state["student"]["weight"].zero_()
            torch.save(state, root / "best.pt")
            with self.assertRaisesRegex(ValueError, "Reloaded AUROC"):
                reload_best(*args)
            path = root / "selected.json"
            path.write_text(json.dumps(dict(json.loads(path.read_text()), epoch=3)))
            with self.assertRaisesRegex(ValueError, "epoch log"):
                reload_best(*args)
