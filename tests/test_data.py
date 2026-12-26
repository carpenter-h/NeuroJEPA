"""Synthetic tests. No download or participant data needed."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from neurojepa.data import (
    MOMENTS,
    REVISION,
    WAVELENGTHS,
    XYZ,
    GeoDataset,
    check_splits,
    convert,
    downloads,
    geo_collate,
    hemoglobin,
    resample,
    trials,
)


def event(onset, duration, trial_type):
    return SimpleNamespace(onset=onset, duration=duration, trial_type=trial_type)


class Channels:
    def __len__(self):
        return 3

    def __getitem__(self, key):
        if key == "channel_id":
            return ["B", "out-of-range", "A"]
        if key == XYZ:
            xyz = [[0, 0, 0, 20, 0, 0], [0, 0, 0, 60, 0, 0], [0, 0, 0, 30, 0, 0]]
            return SimpleNamespace(to_numpy=lambda dtype: np.array(xyz, dtype=dtype))
        raise KeyError(key)


def recording(hz=4.76):
    data = np.random.default_rng(1).uniform(1, 10, (100, 3, 2, 3))
    data[15, 0, 0, 1] = np.nan
    data[16, 2, 0, 0] = 0
    events = [event(0, 2, "Rest"), event(2, 4, "Load-4"), event(9, 3, "Load-2")]
    return SimpleNamespace(
        data=data,
        channels=Channels(),
        time=np.arange(100) / hz,
        sampling_rate=hz,
        wavelengths=WAVELENGTHS,
        moments=MOMENTS,
        events=SimpleNamespace(itertuples=lambda: iter(events)),
    )


def visits():
    return [
        SimpleNamespace(
            id=i,
            info={
                "participant_id": p,
                "split": s,
                "task": "recall",
                "session_id": i,
                "dataset_version": "v1",
            },
            load=recording,
            download=lambda: [Path(__file__)],
        )
        for i, (p, s) in enumerate(
            [("p", "train"), ("p", "train"), ("q", "validation"), ("r", "test")]
        )
    ]


class GeoDataTests(unittest.TestCase):
    def test_concentration_units_and_pairwise_missingness(self):
        # Inject a pair of +/-1% intensity changes around 100 counts.
        # Compare to the analytic two-by-two inverse, with length 3 * 6 cm.
        xyz = np.array([[0.0, 0.0, 0.0, 0.0, 0.03, 0.0]])
        observed = hemoglobin(np.array([[[101, 100]], [[99, 100]], [[0, 98]]]), xyz)
        expected = (
            np.array([768.62, -1207.6])
            * (-np.log10(1.01) * 1e6 / 18)
            / (276 * 768.62 - 1207.6 * 2051.96)
        )
        np.testing.assert_allclose(observed[0, 0], expected)
        self.assertTrue(np.isnan(observed[2]).all())

    def test_recording_reference_and_geometry(self):
        signals = recording()
        grid, x, xyz, qc = convert(signals)
        np.testing.assert_allclose(np.diff(grid), 0.2)
        np.testing.assert_allclose(xyz[:, 3], [0.02, 0.03])
        self.assertEqual(qc["outside_distance"], 1)
        self.assertEqual(qc["missing_samples"], 1)
        self.assertLess(qc["max_error_um"], 0.1)
        np.testing.assert_allclose(np.nanmean(x, axis=(0, 1)), 0.0, atol=1e-6)
        np.testing.assert_allclose(np.nanstd(x, axis=(0, 1)), 1.0, atol=1e-6)
        signals.wavelengths = (905, 690)
        with self.assertRaises(ValueError):
            convert(signals)

    def test_gaps_trial_boundaries_and_padding(self):
        times = np.array([0.0, 0.2, 0.8, 1.0])
        _, scaled = resample(times, np.arange(8).reshape(4, 1, 2), 5)
        self.assertTrue(np.isnan(scaled[2:4]).all())
        self.assertTrue(np.isfinite(scaled[[0, 1, 4, 5]]).all())
        grid = np.arange(180) / 5
        x = np.arange(180 * 4).reshape(180, 2, 2)
        ((padded, row),) = trials([event(0.1, 4.5, "Load-4")], grid, x)
        self.assertEqual(
            (row["y"], row["length"], row["onset"], row["duration"]), (1, 22, 0.1, 4.5)
        )
        np.testing.assert_array_equal(padded[:, :22], x[1:23].reshape(22, 4).T)
        self.assertTrue(np.isnan(padded[:, 22:]).all())
        for duration in (1, 31):
            with self.assertRaises(ValueError):
                list(trials([event(0, duration, "Load-2")], grid, x))

    def test_visit_separation_and_validation_gate(self):
        records = visits()
        check_splits(records)
        records[1].info["split"] = "validation"
        with self.assertRaises(ValueError):
            check_splits(records)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            manifest = {
                "revision": REVISION,
                "conversion_validated": False,
                "recordings": [{"participant": "P", "split": "train"}],
            }
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "validated"):
                GeoDataset(tmp, "train")
            manifest["conversion_validated"] = True
            manifest["recordings"].append({"participant": "P", "split": "val"})
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "crosses"):
                GeoDataset(tmp, "train")

    def test_downloads_preserve_order_and_skip_test_signals(self):
        records = visits()

        def forbidden():
            raise AssertionError("No test recording may be downloaded")

        records[-1].download = forbidden
        for limit, expected in [(None, [0, 1, 2]), (1, [0, 2])]:
            self.assertEqual(
                [rec.id for rec, _ in downloads(records, limit, workers=2)], expected
            )

    def test_collate_preserves_interleaving(self):
        batch = []
        for c in (1, 3):
            x, row = next(
                trials(
                    [event(0, 5, "Load-2")],
                    np.arange(25) / 5,
                    np.arange(50 * c).reshape(25, c, 2),
                )
            )
            batch.append(dict(row, x=x, coords=np.ones((c, 6)), participant="P"))
        data = geo_collate(batch)
        self.assertEqual(tuple(data["x"].shape), (2, 6, 150))
        self.assertTrue(data["x"][0, 2:].isnan().all())
        self.assertTrue(data["coords"][0, 1:].eq(0).all())
        self.assertEqual(data["x"][1, :, 0].tolist(), list(range(6)))


if __name__ == "__main__":
    unittest.main()
