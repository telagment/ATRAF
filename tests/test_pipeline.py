import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from atraf.__main__ import parser, run
from atraf.pipeline import Config, Detector, fit


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        self.config = Config(
            window=12,
            latent=6,
            width=8,
            heads=2,
            auto_epochs=1,
            epochs=2,
            batch_size=7,
            calibration=0.25,
        )
        rng = np.random.default_rng(42)
        self.training = rng.normal(size=(100, 2))
        self.test = rng.normal(size=(27, 2))

    def test_mask_blocks_targets_even_through_residual_and_fourier(self):
        for kind in ("hybrid", "transformer"):
            model = Detector(replace(self.config, model=kind), 2).eval()
            z = torch.randn(4, 6, 2)
            altered = z.clone()
            altered[:, model.hidden] += 100
            torch.testing.assert_close(
                model.predict_hidden(z), model.predict_hidden(altered)
            )
            self.assertTrue(torch.all(model.errors(altered) > model.errors(z)))

    def test_chronological_partial_batch_matches_per_window_reference(self):
        model, history = fit(self.training, self.config)
        self.assertEqual(history["fit_windows"], 64)
        self.assertEqual(history["calibration_windows"], 14)
        self.assertTrue(history["cached"])
        self.assertTrue(
            all(
                not p.requires_grad and p.grad is None
                for p in model.encoder.parameters()
            )
        )
        scores = model.score(self.test)
        self.assertEqual(len(scores), 16)
        np.testing.assert_array_equal(scores, model.score(self.test))
        expected = []
        with torch.no_grad():
            for i in range(len(scores)):
                x = (torch.Tensor(self.test[i : i + 12]) - model.center) / model.scale
                z = model.encoder(x[None])
                expected.append(
                    torch.nn.functional.mse_loss(
                        model.predict_hidden(z), z[:, model.hidden]
                    ).item()
                )
        np.testing.assert_allclose(scores, expected, rtol=2e-5, atol=1e-6)

    def test_calibration_rows_excluded_from_scaling_and_optimization(self):
        model, _ = fit(self.training, self.config)
        shifted = self.training.copy()
        shifted[75:] += 50
        other, _ = fit(shifted, self.config)
        torch.testing.assert_close(
            model.state_dict(), other.state_dict(), rtol=0, atol=0
        )
        np.testing.assert_allclose(
            model.center.numpy(), self.training[:75].mean(0), atol=1e-6
        )
        np.testing.assert_allclose(
            model.scale.numpy(), self.training[:75].std(0), atol=1e-6
        )
        self.assertEqual(
            model.threshold,
            np.quantile(
                model.score(self.training[75:]), 1 - self.config.q, method="higher"
            ),
        )

    def test_cache_and_streaming_one_channel(self):
        x = self.training[:, 0]
        config = replace(self.config, model="transformer", layers=1, method="kqp")
        cached, _ = fit(x, config)
        streamed, history = fit(x, replace(config, cache_mb=0))
        self.assertFalse(history["cached"])
        np.testing.assert_allclose(
            cached.score(x), streamed.score(x), rtol=1e-4, atol=1e-6
        )
        self.assertAlmostEqual(cached.threshold, streamed.threshold, places=5)

    def test_constant_series_and_one_test_window(self):
        model, _ = fit(np.ones(100), replace(self.config, method="kqp"))
        self.assertTrue(torch.equal(model.scale, torch.ones_like(model.scale)))
        self.assertEqual(model.score(np.ones(12)).shape, (1,))
        scores = model.score(np.ones(100))
        self.assertTrue(np.allclose(scores, model.threshold, atol=1e-6))

    def test_training_is_independent_of_labels_and_checkpoint_needs_no_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data.npz"
            outputs = []
            for name, labels in (("normal", np.zeros(27)), ("abnormal", np.ones(27))):
                np.savez(
                    data, training=self.training, test=self.test, test_labels=labels
                )
                opts = parser().parse_args(
                    [
                        "train",
                        "--data",
                        str(data),
                        "--output",
                        str(root / name),
                        "--device",
                        "cpu",
                        "--threads",
                        "1",
                        "--window",
                        "12",
                        "--latent",
                        "6",
                        "--auto-epochs",
                        "1",
                        "--epochs",
                        "1",
                        "--batch-size",
                        "7",
                    ]
                )
                summary = run(opts)
                self.assertIsNone(summary["endpoint_metrics"]["roc_auc"])
                self.assertEqual(
                    summary["window_metrics"]["tp"], int(labels[0]) * summary["alarms"]
                )
                outputs.append(name)
            np.savez(data, test=self.test)
            summary = run(
                parser().parse_args(
                    [
                        "score",
                        "--checkpoint",
                        str(root / "normal/model.pt"),
                        "--data",
                        str(data),
                        "--output",
                        str(root / "restored"),
                        "--device",
                        "cpu",
                        "--threads",
                        "1",
                    ]
                )
            )
            self.assertIsNone(summary["window_metrics"])
            with np.load(root / "restored/scores.npz") as actual:
                self.assertNotIn("label", actual)
                np.testing.assert_array_equal(actual["end"], np.arange(11, 27))
                for name in outputs:
                    with np.load(root / name / "scores.npz") as expected:
                        for key in ("score", "alarm", "start", "end"):
                            np.testing.assert_array_equal(actual[key], expected[key])
                    report = json.loads((root / name / "summary.json").read_text())
                    self.assertEqual(report["threshold"], summary["threshold"])

    def test_decoded_error_replaces_hidden_tokens_and_reloads(self):
        config = replace(self.config, score_space="decoded")
        model, _ = fit(self.training, config)
        with torch.no_grad():
            batch = (torch.Tensor(self.test[:12])[None] - model.center) / model.scale
            latent = model.encoder(batch)
            restored = latent.clone()
            restored[:, model.hidden] = model.predict_hidden(latent)
            expected = nn.functional.mse_loss(model.decoder(restored), batch)
            torch.testing.assert_close(model(batch)[0], expected)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "detector.pt"
            model.save(path)
            loaded = Detector.load(path)
            self.assertEqual(model.threshold, loaded.threshold)
            np.testing.assert_array_equal(
                model.score(self.test), loaded.score(self.test)
            )

    def test_future_changes_do_not_affect_earlier_scores(self):
        model, _ = fit(self.training, self.config)
        perturbed = self.test.copy()
        perturbed[19:] += 1000
        # The first eight windows end at indices 11 through 18.
        np.testing.assert_array_equal(
            model.score(self.test)[:8], model.score(perturbed)[:8]
        )

    def test_csv_cli_distinguishes_endpoint_and_overlap_labels(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, array in (("train", self.training), ("test", self.test)):
                np.savetxt(root / name, array, delimiter=";", header="A;B", comments="")
            labels = np.zeros(27)
            labels[[0, 14]] = 1
            np.savetxt(root / "labels", labels, header="alarm", comments="")
            summary = run(
                parser().parse_args(
                    [
                        "train",
                        "--train-csv",
                        str(root / "train"),
                        "--test-csv",
                        str(root / "test"),
                        "--labels-csv",
                        str(root / "labels"),
                        "--output",
                        str(root / "run"),
                        "--device",
                        "cpu",
                        "--threads",
                        "1",
                        "--window",
                        "12",
                        "--latent",
                        "6",
                        "--auto-epochs",
                        "1",
                        "--epochs",
                        "1",
                    ]
                )
            )
            for key, positives in (("window_metrics", 13), ("endpoint_metrics", 1)):
                metrics = summary[key]
                self.assertEqual(metrics["tp"] + metrics["fn"], positives)
                self.assertEqual(metrics["tp"] + metrics["fp"], summary["alarms"])
            np.savetxt(
                root / "test",
                self.test[:, ::-1],
                delimiter=";",
                header="B;A",
                comments="",
            )
            with self.assertRaisesRegex(ValueError, "order"):
                run(
                    parser().parse_args(
                        [
                            "score",
                            "--checkpoint",
                            str(root / "run/model.pt"),
                            "--test-csv",
                            str(root / "test"),
                            "--output",
                            str(root / "other"),
                            "--device",
                            "cpu",
                            "--threads",
                            "1",
                        ]
                    )
                )

    def test_split_and_config_validation(self):
        for kw in (
            {"window": 5},
            {"score_space": "unknown"},
            {"latent": 2},
            {"epochs": 0},
            {"heads": 3},
            {"layers": 1},
            {"q": 1},
            {"calibration": 0},
            {"cache_mb": -1},
        ):
            with self.assertRaises(ValueError):
                replace(self.config, **kw)
        with self.assertRaises(ValueError):
            fit(self.training[:30], self.config)
        with self.assertRaises(ValueError):
            Detector(self.config, 2).score(np.zeros((12, 1)))
