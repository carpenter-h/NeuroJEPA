"""Whole-trial load classification and optional within-trial GeoNIRS self-distillation."""

import copy
import inspect
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .weights import HASHES, SOURCE_SHA256, verify

PATCH = 10
MAX_PATCHES = 15
WIDTH = 2 * 16 * 64
SCALE_M = 0.02546058255683924


def load_encoder(weights):
    from braindecode.models import GeoNIRS
    from safetensors.torch import load_file

    verify(inspect.getfile(GeoNIRS), SOURCE_SHA256)
    weights = Path(weights)
    for name, digest in HASHES.items():
        verify(weights / name, digest)
    config = json.loads((weights / "config.json").read_text())
    config.pop("braindecode_version")
    config.update(activation=nn.GELU, channel_order="interleaved")
    model = GeoNIRS(**config)
    # The conversion excludes this unused, window-dependent readout.
    model.final_layer = nn.Identity()
    state = load_file(str(weights / "model.safetensors"))
    if len(state) != 211:
        raise ValueError("Expected all 211 GeoNIRS encoder tensors")
    model.load_state_dict(state, strict=True)
    return model


def geometry_vectors(optodes):
    """Batched equivalent of the pinned _optode_geometry, not raw loc[3:9]."""
    present = torch.isfinite(optodes).all(-1) & optodes.ne(0).any(-1)
    src, det = optodes.masked_fill(~present[..., None], 0).chunk(2, -1)
    mid = (src + det) / 2
    center = mid.sum(1, keepdim=True) / present.sum(1)[:, None, None].clamp_min(1)
    vectors = torch.cat([mid - center, det - src], dim=-1) / SCALE_M
    return vectors.masked_fill(~present[..., None], 0)


def tokens(encoder, x, geometry):
    encoded = encoder.encode(x, geometry=geometry)
    b, _, t = x.shape
    p = t // PATCH
    z, v = encoded["foundation"], encoded["valid"]
    if z.shape != (b, 2, 16, p, 64) or v.shape != (b, 16, p):
        raise ValueError("Unexpected GeoNIRS token axes")
    # The compressor broadcasts time validity across the 16 latents.
    return z.movedim(3, 1).flatten(2), v[:, 0]


def span_mask(valid, generator=None):
    """Random contiguous 30% span. Split spans only at gaps in valid time."""
    rows = valid.cpu().tolist()
    hidden = torch.zeros_like(valid, device="cpu")
    for i, row in enumerate(rows):
        count = sum(row)
        if count < 2:
            raise ValueError("Need at least two valid time patches per trial")
        remaining = int(count * 0.3 + 0.5)
        while remaining:
            for width in range(remaining, 0, -1):
                starts = [
                    s for s in range(len(row) - width + 1) if all(row[s : s + width])
                ]
                if starts:
                    start = starts[
                        torch.randint(len(starts), (), generator=generator).item()
                    ]
                    row[start : start + width] = [False] * width
                    hidden[i, start : start + width] = True
                    remaining -= width
                    break
    return hidden.to(valid.device)


class LoadHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(WIDTH, 32)
        self.readout = nn.Sequential(
            nn.Flatten(),
            nn.Linear(MAX_PATCHES * 32, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, features, valid):
        seq = self.proj(features).masked_fill(~valid[..., None], 0)
        padded = F.pad(seq, (0, 0, 0, MAX_PATCHES - seq.size(1)))
        return self.readout(padded).squeeze(-1)


class PatchPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(WIDTH, 128)
        self.query = nn.Parameter(torch.randn(128) * 0.02)
        self.position = nn.Parameter(torch.randn(MAX_PATCHES, 128) * 0.02)
        layer = nn.TransformerEncoderLayer(
            128,
            4,
            dim_feedforward=256,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, 2, norm=nn.LayerNorm(128), enable_nested_tensor=False
        )
        self.decode = nn.Linear(128, WIDTH)

    def forward(self, visible, hidden, valid):
        q = torch.where(hidden[..., None], self.query, self.project(visible))
        q = q + self.position[: q.size(1)]
        # True missing patches cannot contribute keys. Artificial queries can.
        out = self.context(q, src_key_padding_mask=~valid)
        return self.decode(out[hidden])


class GeoRecall(nn.Module):
    def __init__(self, weights, joint):
        super().__init__()
        self.student = load_encoder(weights)
        self.classifier = LoadHead()
        self.teacher = (
            copy.deepcopy(self.student).requires_grad_(False).eval() if joint else None
        )
        self.predictor = PatchPredictor() if joint else None

    def train(self, mode=True):
        super().train(mode)
        if self.teacher is not None:
            self.teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum=0.996):
        if self.teacher is not None:
            for target, source in zip(
                self.teacher.parameters(), self.student.parameters(), strict=True
            ):
                target.lerp_(source, 1 - momentum)

    def predict_hidden(self, x, geometry, hidden, valid):
        # Mask before any temporal attention. NaNs keep the absolute time slots
        # but remove the signal from GeoNIRS. Only the predictor reopens them.
        masked = x.masked_fill(
            hidden.repeat_interleave(PATCH, dim=1)[:, None], torch.nan
        )
        visible, visible_valid = tokens(self.student, masked, geometry)
        if not torch.equal(visible_valid, valid & ~hidden):
            raise ValueError("Masked encoder validity disagrees with requested span")
        return self.predictor(visible, hidden, valid)

    def forward(self, x, geometry, y=None, *, auxiliary=True, generator=None):
        """Interleaved (B, 2*C, T), (B, C, 6) source then detector in metres.

        NaN-pad x, zero-pad optodes, use a separate CPU generator for masks.
        Set auxiliary=False at inference to run only student and classifier.
        """
        b, channels, t = x.shape
        if channels % 2 or geometry.shape != (b, channels // 2, 6):
            raise ValueError(
                "Expected one pair of optodes per interleaved HbO/HbR pair"
            )
        if not 0 < t <= PATCH * MAX_PATCHES or t % PATCH:
            raise ValueError("Provide one to fifteen complete 10-sample patch slots")
        geometry = geometry_vectors(geometry)
        features, valid = tokens(self.student, x, geometry)
        if not valid.any(1).all():
            raise ValueError("Trial with no valid time patch")
        logits = self.classifier(features, valid)
        bce = (
            None
            if y is None
            else F.binary_cross_entropy_with_logits(
                logits.float(), y.float().reshape_as(logits)
            )
        )
        hidden = torch.zeros_like(valid)
        jepa = None
        if auxiliary and self.teacher is not None:
            hidden = span_mask(valid, generator)
            prediction = self.predict_hidden(x, geometry, hidden, valid)
            with torch.no_grad():
                target, _ = tokens(self.teacher, x, geometry)
            jepa = (
                1
                - F.cosine_similarity(
                    prediction.float(), target[hidden].float(), dim=-1
                )
            ).mean()
        return {
            "logits": logits,
            "bce": bce,
            "jepa": jepa,
            "features": features,
            "valid": valid,
            "hidden": hidden,
        }


def sigreg(z, projections=256, *, generator=None):
    """Gaussian characteristic function discrepancy over valid timestamp vectors."""
    a = F.normalize(
        torch.randn(z.shape[-1], projections, device=z.device, generator=generator),
        dim=0,
    )
    t = torch.linspace(0, 3, 17, device=z.device)
    phi = (-t.square() / 2).exp()
    angle = (z.float() @ a).unsqueeze(-1) * t
    err = (angle.cos().mean(0) - phi).square() + angle.sin().mean(0).square()
    return 2 * len(z) * torch.trapezoid(err * phi, t).mean()
