"""Command line interface for fitting or reusing an ATRAF detector."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .data import load_csv, load_npz, window_labels
from .metrics import evaluate
from .pipeline import Config, Detector, fit


def parser():
    cli = argparse.ArgumentParser(prog="python -m atraf", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit, calibrate, save and evaluate")
    score = commands.add_parser("score", help="reuse a calibrated checkpoint")
    for command in (train, score):
        inputs = command.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--data", type=Path, help="NPZ archive")
        inputs.add_argument(
            "--test-csv", type=Path, help="numeric test CSV with header"
        )
        command.add_argument(
            "--labels-csv", type=Path, help="single binary column with header"
        )
        command.add_argument(
            "--delimiter", default=";", help="CSV delimiter (default ;)"
        )
        command.add_argument(
            "--output", type=Path, required=True, help="directory for this run"
        )
        command.add_argument(
            "--device", choices=["auto", "cpu", "cuda"], default="auto"
        )
        command.add_argument(
            "--threads", type=int, default=2, help="PyTorch CPU threads (default 2)"
        )
    score.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument(
        "--train-csv", type=Path, help="features with the same header as test CSV"
    )
    defaults = Config()
    descriptions = {
        "window": "raw samples per window",
        "latent": "tokens per encoded window",
        "model": "hybrid or transformer",
        "score_space": "latent or decoded reconstruction error",
        "width": "attention embedding width",
        "layers": "total attention and Fourier layers",
        "heads": "attention heads",
        "dropout": "training dropout probability",
        "auto_epochs": "autoencoder epochs",
        "epochs": "masked reconstruction epochs",
        "batch_size": "windows per batch",
        "calibration": "fraction of training rows reserved for the threshold",
        "q": "nominal upper tail fraction",
        "method": "quantile or kqp",
        "cache_mb": "maximum MiB for cached training tokens, 0 to disable",
        "seed": "PyTorch random seed",
    }
    for key, help_text in descriptions.items():
        default = getattr(defaults, key)
        train.add_argument(
            "--" + key.replace("_", "-"),
            type=type(default),
            default=default,
            help=f"{help_text} (default {default})",
        )
    return cli


def run(args):
    training = args.command == "train"
    if args.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable, choose --device cpu or auto")

    train_csv = getattr(args, "train_csv", None)
    if args.data:
        if train_csv or args.labels_csv:
            raise ValueError("CSV arguments cannot be combined with --data")
        series = load_npz(args.data, training=training)
    else:
        if training and train_csv is None:
            raise ValueError("--train-csv is required for training with CSV inputs")
        series = load_csv(
            args.test_csv,
            train_path=train_csv,
            label_path=args.labels_csv,
            delimiter=args.delimiter,
        )
    if training:
        config = Config(**{name: getattr(args, name) for name in asdict(Config())})
        if len(series.test) < config.window:
            raise ValueError("test series is shorter than one window")
        detector, history = fit(series.training, config, device, columns=series.columns)
    else:
        detector = Detector.load(args.checkpoint, device)
        if detector.columns != series.columns:
            raise ValueError("test feature names or order differ from the checkpoint")
        config = detector.config
        history = None

    scores = detector.score(series.test)
    start = np.arange(len(scores))
    arrays = {
        "start": start,
        "end": start + config.window - 1,
        "score": scores,
        "alarm": scores > detector.threshold,
    }
    metrics = endpoint_metrics = None
    if series.labels is not None:
        arrays["label"] = window_labels(series.labels, config.window)
        arrays["end_label"] = series.labels[config.window - 1 :]
        metrics = evaluate(scores, arrays["label"], detector.threshold)
        endpoint_metrics = evaluate(scores, arrays["end_label"], detector.threshold)
    summary = {
        "version": __version__,
        "torch": str(torch.__version__),
        "device": device,
        "threads": args.threads,
        "config": asdict(config),
        "training": history,
        "training_source": str(args.data or train_csv) if training else None,
        "checkpoint_source": None if training else str(args.checkpoint),
        "test_source": str(args.data or args.test_csv),
        "label_source": str(args.labels_csv) if args.labels_csv else None,
        "features": detector.channels,
        "columns": detector.columns,
        "test_windows": len(scores),
        "threshold": detector.threshold,
        "alarms": int(arrays["alarm"].sum()),
        "endpoint_metrics": endpoint_metrics,
        "window_metrics": metrics,
    }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if training:
        detector.save(output / "model.pt")
    np.savez_compressed(output / "scores.npz", **arrays)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    return summary


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        summary = run(args)
    except (ValueError, OSError, FloatingPointError) as error:
        cli.error(str(error))
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
