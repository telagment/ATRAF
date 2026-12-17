"""Time two CPU operations on synthetic inputs, excluding model and data loading."""

import argparse
import math
import statistics
import timeit

import numpy as np
import torch
from scipy.stats import norm

from atraf.metrics import kqp


def scalar_kqp(scores, q):
    """Scalar notebook CDF loop with the same boundary correction as kqp."""
    n = len(scores)
    p = 1 - q
    h = math.sqrt(p * q / (n + 1))
    result = 0.0
    for i, score in enumerate(np.sort(scores), 1):
        a = (i / n - p) / h
        b = ((i - 1) / n - p) / h
        result += (norm.cdf(a) - norm.cdf(b)) * score
    return result / (norm.cdf((1 - p) / h) - norm.cdf(-p / h))


def scalar_mse(batches):
    loss = torch.nn.MSELoss()
    scores = np.empty(sum(len(out) for out, _ in batches))
    offset = 0
    for out, target in batches:
        for j in range(len(out)):
            scores[offset + j] = loss(out[j, 40:60, :], target[j, 40:60, :])
        offset += len(out)
    return scores


def batched_mse(batches):
    return torch.cat(
        [
            (out[:, 40:60] - target[:, 40:60]).square().mean(dim=(1, 2))
            for out, target in batches
        ]
    ).numpy()


def compare(name, scalar, vectorized, repeats):
    # Warm up both paths and check the same input before timing.
    np.testing.assert_allclose(scalar(), vectorized(), rtol=1e-6, atol=1e-8)
    times = [
        statistics.median(timeit.repeat(fn, number=1, repeat=repeats)) * 1000
        for fn in (scalar, vectorized)
    ]
    print(
        f"{name}: {times[0]:.4f} ms scalar, {times[1]:.4f} ms vectorized, "
        f"{times[0] / times[1]:.1f}x"
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=1642)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(vars(args).values()) < 1:
        parser.error("windows, batch size and repeats must be positive")

    torch.set_num_threads(1)
    torch.manual_seed(42)
    out, target = torch.randn(2, args.windows, 100, 2)
    batches = list(zip(out.split(args.batch_size), target.split(args.batch_size)))
    scores = scalar_mse(batches)
    print(
        f"CPU, one PyTorch thread, {args.windows} windows, batch size "
        f"{args.batch_size}, median of {args.repeats} runs"
    )
    compare(
        "Masked MSE",
        lambda: scalar_mse(batches),
        lambda: batched_mse(batches),
        args.repeats,
    )
    compare(
        "KQp", lambda: scalar_kqp(scores, 0.1), lambda: kqp(scores, 0.1), args.repeats
    )


if __name__ == "__main__":
    main()
