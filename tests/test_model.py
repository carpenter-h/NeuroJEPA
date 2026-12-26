"""Set GEONIRS_WEIGHTS to a verified cache to repeat tests on the actual checkpoint."""

import os
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from neurojepa.model import GeoRecall, geometry_vectors, span_mask

WEIGHTS = os.environ.get("GEONIRS_WEIGHTS")


class _TestEncoder(nn.Module):
    """Tiny differentiable test double for offline tests only."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(64))

    def encode(self, x, geometry):
        b, c, t = x.shape
        patches = x.reshape(b, c // 2, 2, t // 10, 10)
        valid = (patches.isfinite().all(2).sum(-1) >= 8).any(1)
        signal = patches.nan_to_num().sum((1, 4))
        z = signal[:, :, None, :, None] * self.scale
        return {
            "foundation": z.expand(-1, -1, 16, -1, -1),
            "valid": valid[:, None].expand(-1, 16, -1),
        }


class GeoRecallTests(unittest.TestCase):
    def build(self, joint=True):
        torch.manual_seed(35)
        with patch("neurojepa.model.load_encoder", return_value=_TestEncoder()):
            return GeoRecall(None, joint)

    def setUp(self):
        self.model = self.build()
        self.x = torch.randn(2, 6, 60)
        self.x[0, :, 20:30] = torch.nan
        self.x[1, :, 47:] = torch.nan
        self.optodes = torch.randn(2, 3, 6) * 0.025
        self.y = torch.tensor([0, 1])

    def test_mask_counts_and_gaps(self):
        valid = torch.tensor([[True] * 15, [True, False] * 7 + [True]])
        mask = span_mask(valid, torch.Generator().manual_seed(4))
        self.assertEqual(mask.sum(1).tolist(), [5, 2])
        self.assertFalse((mask & ~valid).any())
        self.assertEqual(mask[0].nonzero().diff(dim=0).flatten().tolist(), [1] * 4)
        with self.assertRaises(ValueError):
            span_mask(torch.tensor([[False, True]]))

    def test_auxiliary_and_classifier_routes(self):
        model = self.model.train()
        self.assertFalse(model.teacher.training)
        self.assertTrue(all(not p.requires_grad for p in model.teacher.parameters()))
        out = model(self.x, self.optodes, self.y)
        self.assertEqual(out["features"].shape, (2, 6, 2048))
        self.assertEqual(out["valid"].sum(1).tolist(), [5, 4])
        self.assertTrue(torch.isfinite(out["features"]).all())
        self.assertTrue(0 <= out["jepa"].item() <= 2)
        for key, active, inactive in [
            ("bce", model.classifier, model.predictor),
            ("jepa", model.predictor, model.classifier),
        ]:
            model.zero_grad(set_to_none=True)
            out[key].backward()
            for module in (active, model.student):
                grads = [p.grad for p in module.parameters()]
                self.assertTrue(
                    all(g is not None and g.isfinite().all() for g in grads)
                )
                self.assertGreater(sum(g.abs().sum() for g in grads), 0)
            for module in (inactive, model.teacher):
                self.assertTrue(all(p.grad is None for p in module.parameters()))

    @torch.no_grad()
    def test_ema(self):
        model = self.model
        old = [p.clone() for p in model.teacher.parameters()]
        for orig, p in zip(old, model.student.parameters(), strict=True):
            torch.testing.assert_close(p, orig)
            p.add_(1)
        model.update_teacher()
        for orig, p in zip(old, model.teacher.parameters(), strict=True):
            torch.testing.assert_close(p, orig + 0.004)

    @torch.no_grad()
    def test_padding_and_control(self):
        control = self.build(joint=False).eval()
        self.assertIsNone(control.teacher)
        self.assertIsNone(control.predictor)
        original = control(self.x, self.optodes, self.y)
        self.assertIsNone(original["jepa"])
        self.assertFalse(original["hidden"].any())
        padded = control(
            F.pad(self.x, (0, 90, 0, 2), value=torch.nan),
            F.pad(self.optodes, (0, 0, 0, 1)),
            self.y,
        )
        torch.testing.assert_close(
            original["logits"], padded["logits"], rtol=1e-4, atol=1e-5
        )
        with patch.object(self.model.teacher, "encode", side_effect=AssertionError):
            joint = self.model.eval()(self.x, self.optodes, self.y, auxiliary=False)
        torch.testing.assert_close(original["logits"], joint["logits"])
        self.assertIsNone(joint["jepa"])

    @torch.no_grad()
    def test_masked_input_cannot_change_prediction(self):
        model = self.model.eval()
        out = model(self.x, self.optodes, self.y)
        hidden = out["hidden"]
        changed = self.x.masked_fill(hidden.repeat_interleave(10, 1)[:, None], 1000.0)
        args = (geometry_vectors(self.optodes), hidden, out["valid"])
        torch.testing.assert_close(
            model.predict_hidden(self.x, *args), model.predict_hidden(changed, *args)
        )


@unittest.skipUnless(WEIGHTS, "Set GEONIRS_WEIGHTS for checkpoint tests")
class PinnedGeoRecallTests(GeoRecallTests):
    def build(self, joint=True):
        torch.manual_seed(35)
        return GeoRecall(WEIGHTS, joint)

    def test_matches_braindecode_geometry(self):
        from braindecode.models.geonirs import _optode_geometry

        from neurojepa.model import SCALE_M

        optodes = self.optodes[0]
        optodes[-1].zero_()
        channels = [
            {"loc": [0.0, 0.0, 0.0, *row]} for row in optodes.tolist() for _ in range(2)
        ]
        expected = _optode_geometry(channels, "interleaved", SCALE_M)
        torch.testing.assert_close(
            geometry_vectors(optodes[None])[0], torch.from_numpy(expected)
        )


if __name__ == "__main__":
    unittest.main()
