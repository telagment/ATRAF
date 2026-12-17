"""One epoch per stage on all bundled files. This is a pipeline check, not a ranking."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from atraf.data import load_npz, window_labels
from atraf.metrics import evaluate
from atraf.pipeline import Config, Detector, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score-space", choices=("latent", "decoded"), default="latent"
    )
    options = parser.parse_args()
    torch.set_num_threads(2)
    config = Config(auto_epochs=1, epochs=1, score_space=options.score_space)
    files = sorted((Path(__file__).resolve().parents[1] / "dataset").glob("*.npz"))
    if not files:
        raise FileNotFoundError("No NPZ archives under dataset/")
    with TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "model.pt"
        for path in files:
            data = load_npz(path)
            detector, _ = fit(data.training, config)
            scores = detector.score(data.test)
            labels = window_labels(data.labels, config.window)
            metrics = evaluate(scores, labels, detector.threshold)
            count = len(data.test) - config.window + 1
            np.testing.assert_equal(
                sum(metrics[k] for k in ("tp", "fp", "tn", "fn")), count
            )
            detector.save(checkpoint)
            loaded = Detector.load(checkpoint)
            np.testing.assert_equal(loaded.threshold, detector.threshold)
            np.testing.assert_array_equal(loaded.score(data.test), scores)
            print(f"{path.name} passed ({count} windows)", flush=True)


if __name__ == "__main__":
    main()
