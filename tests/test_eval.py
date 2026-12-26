"""Paired evaluation and input schedule checks on synthetic trials."""

import unittest

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from neurojepa.metrics import metrics, paired
from neurojepa.train import (
    batches,
    gradient_norm,
    objective,
    sample_channels,
)


class PairedTests(unittest.TestCase):
    def test_sigreg_preserves_dropout_rng_and_ignores_padding(self):
        from neurojepa.model import sigreg

        z = torch.randn(3, 5, 64, requires_grad=True)
        valid = torch.arange(5)[None, :] < torch.tensor([3, 4, 5])[:, None]
        before = torch.get_rng_state()
        loss = sigreg(z[valid], generator=torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        loss.backward()
        self.assertGreater(z.grad[valid].norm().item(), 0)
        self.assertEqual(z.grad[~valid].norm().item(), 0)
        torch.testing.assert_close(
            loss, sigreg(z[valid], generator=torch.Generator().manual_seed(42))
        )

    def test_optional_gradient_clipping(self):
        p = torch.nn.Parameter(torch.zeros(2))
        p.grad = torch.tensor([3.0, 4.0])
        self.assertEqual(gradient_norm([p], None), 5.0)
        self.assertTrue(torch.equal(p.grad, torch.tensor([3.0, 4.0])))
        self.assertEqual(gradient_norm([p], 1.0), 5.0)
        torch.testing.assert_close(p.grad, torch.tensor([0.6, 0.8]))
        p.grad[0] = float("nan")
        with self.assertRaises(RuntimeError):
            gradient_norm([p], None)

    def test_weight_scales_only_auxiliary_gradient(self):
        bce, jepa = (torch.tensor(x, requires_grad=True) for x in (0.5, 0.25))
        loss = objective(bce, jepa, 10)
        self.assertEqual(loss.item(), 3)
        loss.backward()
        self.assertEqual((bce.grad.item(), jepa.grad.item()), (1, 10))
        self.assertIs(objective(bce, None, 10), bce)
        self.assertEqual(objective(0.5, 0.25, 1), 0.75)

    def test_cluster_interval_matches_explicit_repeated_visits(self):
        g = np.repeat([0, 1, 2], [4, 2, 4])
        y = np.tile([0, 1], 5)
        rows = [{"participant": p, "y": label} for p, label in zip(g, y, strict=True)]
        rng = np.random.default_rng(99)
        pairs = rng.integers(-1, 2, (3, 2, len(g)))
        result = paired(rows, pairs, draws=40)

        def delta(indices):
            return np.mean(
                [
                    roc_auc_score(y[indices], j[indices])
                    - roc_auc_score(y[indices], b[indices])
                    for b, j in pairs
                ]
            )

        counts = np.random.default_rng(10).multinomial(3, [1 / 3] * 3, 40)
        draws = [delta(np.repeat(np.arange(len(g)), c[g])) for c in counts]
        self.assertAlmostEqual(result["delta"], delta(np.arange(len(g))))
        np.testing.assert_allclose(
            result["ci"], np.quantile(draws, [0.025, 0.975]), atol=1e-12
        )
        self.assertEqual(result["participants"], 3)

    def test_metrics_use_four_as_positive_and_handle_ties(self):
        m = metrics([0, 1], [-2, 2])
        self.assertEqual(m["auroc"], 1)
        self.assertEqual(m["balanced_accuracy"], 1)
        self.assertAlmostEqual(m["classification"], np.log1p(np.exp(-2)))
        self.assertAlmostEqual(m["ece"], 1 / (1 + np.exp(2)))
        self.assertEqual(metrics([0, 1], [0, 0])["auroc"], 0.5)
        with self.assertRaises(ValueError):
            metrics([0, 1], [0, np.nan])

    def test_montage_and_order(self):
        row = {
            "recording": "visit",
            "channels": 700,
            "coords": np.arange(700)[:, None],
            "x": np.arange(1400)[:, None],
        }
        a, b, c = (sample_channels(row, s) for s in (7, 7, 8))
        self.assertEqual(a["channels"], 512)
        np.testing.assert_array_equal(a["x"], b["x"])
        np.testing.assert_array_equal(a["coords"] * 2, a["x"][::2])
        np.testing.assert_array_equal(a["coords"] * 2 + 1, a["x"][1::2])
        self.assertFalse(np.array_equal(a["x"], c["x"]))
        data = [row] * 23
        order = np.concatenate(batches(data, 8, 7))
        np.testing.assert_array_equal(order, np.concatenate(batches(data, 8, 7)))
        np.testing.assert_array_equal(np.sort(order), np.arange(23))
        np.testing.assert_array_equal(np.concatenate(batches(data, 8)), np.arange(23))
