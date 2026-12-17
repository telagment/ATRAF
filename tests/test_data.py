import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from atraf.data import Series, load_csv, load_npz, window_labels, windows


class DataTest(unittest.TestCase):
    def test_windows_share_storage_and_keep_time_order(self):
        x = np.arange(14, dtype=np.float32).reshape(7, 2)
        view = windows(x, 3).numpy()
        self.assertTrue(np.shares_memory(view, x))
        np.testing.assert_array_equal(view, [x[i : i + 3] for i in range(5)])
        for width in (0, -1, 8):
            with self.assertRaises(ValueError):
                windows(x, width)

    def test_window_labels_at_edges_and_contiguous_anomalies(self):
        labels = np.array([1, 0, 0, 0, 1, 1, 0, 0, 0, 1], dtype=bool)
        for width in (1, 2, 3, len(labels)):
            expected = [
                labels[i : i + width].any() for i in range(len(labels) - width + 1)
            ]
            np.testing.assert_array_equal(window_labels(labels, width), expected)
        for width in (0, -1, len(labels) + 1):
            with self.assertRaises(ValueError):
                window_labels(labels, width)

    def test_invalid_series(self):
        for features in ([], [np.nan], [np.inf], ["bad"], np.ones((1, 2, 3))):
            with self.assertRaises(ValueError):
                Series(None, features, None)
        with self.assertRaises(ValueError):
            Series([[1, 2]], [1, 2], None)
        for labels in ([0], [1, 2], [[0], [1]]):
            with self.assertRaises(ValueError):
                Series(None, [1, 2], labels)

    def test_npz_formats_and_inference_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.npz"
            np.savez(path, test=[2, 3, 5], test_labels=[0, 1, 0])
            with self.assertRaises(ValueError):
                load_npz(path)
            data = load_npz(path, training=False)
            self.assertIsNone(data.training)
            self.assertEqual(data.test.shape, (3, 1))
            self.assertEqual(data.test.dtype, np.float32)
            np.testing.assert_array_equal(data.labels, [0, 1, 0])
            np.savez(path, training=[1, 2], test=[2, 3, 5], idx_anomaly_test=[1])
            np.testing.assert_array_equal(load_npz(path).labels, data.labels)

    def test_npz_rejects_ambiguous_or_invalid_annotations(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.npz"
            for indices in ([-1], [3], [0.5], [[1]]):
                np.savez(path, test=[1, 2, 3], idx_anomaly_test=indices)
                with self.assertRaises(ValueError):
                    load_npz(path, training=False)
            np.savez(path, test=[1], idx_anomaly_test=[0], test_labels=[1])
            with self.assertRaises(ValueError):
                load_npz(path, training=False)
            # Matching offsets alone cannot verify the alignment of the test split.
            np.savez(
                path,
                test=[1, 2],
                idx_anomaly_test=[-1],
                idx_anomaly=[1],
                readings=[3, 4],
                train_std=[1],
                train_m=[0],
            )
            with self.assertRaises(ValueError):
                load_npz(path, training=False)

    def test_gesture_matches_independent_archive_after_rebasing(self):
        folder = Path(__file__).resolve().parents[1] / "dataset"
        with self.assertWarnsRegex(UserWarning, "Rebased"):
            gesture = load_npz(folder / "gesture.npz")
        reference = load_npz(folder / "ann_gun_CentroidA.npz")
        np.testing.assert_array_equal(gesture.test, reference.test)
        np.testing.assert_array_equal(gesture.labels, reference.labels)
        np.testing.assert_array_equal(
            np.flatnonzero(gesture.labels), np.arange(2071, 2810)
        )

    def test_csv_checks_header_order_and_separate_labels(self):
        with TemporaryDirectory() as tmp:
            train, test, labels = (
                Path(tmp) / name for name in ("train", "test", "labels")
            )
            train.write_text("x;y\n1;2\n", encoding="utf-8-sig")
            test.write_text("x;y\n3;4\n5;6\n", encoding="utf-8")
            labels.write_text("alarm\n0\n1\n", encoding="utf-8")
            series = load_csv(test, train_path=train, label_path=labels)
            self.assertEqual(series.columns, ["x", "y"])
            np.testing.assert_array_equal(series.training, [[1, 2]])
            np.testing.assert_array_equal(series.test, [[3, 4], [5, 6]])
            np.testing.assert_array_equal(series.labels, [0, 1])
            for header in ("y;x", "x;x", "x;"):
                train.write_text(f"{header}\n1;2\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_csv(test, train_path=train)
