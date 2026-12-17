# ATRAF 2.0

ATRAF detects unusual windows in univariate and multivariate time series. A dense autoencoder compresses each window. A Transformer or Transformer–Fourier model then reconstructs hidden tokens from the remaining latent sequence.

Use [ATRAF.ipynb](ATRAF.ipynb) or the command line below. Both run the shared [Python implementation](atraf/) on CPU or CUDA. This release consolidates the older dataset-specific notebooks into a single implementation. Historical experiment outputs are no longer part of the working tree; outputs from new runs are written to `runs/`.

## Run an experiment

From the repository root, use a Python 3.10+ environment with a compatible PyTorch build. The notebook also needs Jupyter and Matplotlib.

```bash
python -m pip install -r requirements.txt
python -m atraf train --data dataset/ecg_1.npz --output runs/ecg1 --device cpu
python -m atraf score --checkpoint runs/ecg1/model.pt --data dataset/ecg_1.npz --output runs/replay
```

The default model has one attention layer followed by one Fourier layer. For a short run, add `--auto-epochs 1 --epochs 1`. Omit `--device` to select CUDA when available. Run `python -m atraf train --help` for all settings. Use a separate output directory per experiment because files with the same names are replaced.

| File | Contents |
| --- | --- |
| `model.pt` | Training output with weights, normalization, configuration, CSV feature names and the fixed threshold. Load only trusted ATRAF 2 checkpoints. |
| `scores.npz` | Zero-based inclusive `start` and `end`, continuous `score` and Boolean `alarm`. Annotated runs also include `label` for overlap and `end_label` for the endpoint. |
| `summary.json` | Configuration, split sizes, losses, threshold, alarm count and both sets of metrics when labels exist. |

The saved detector can score new series without retraining or reading training rows. Use the same feature order, units and upstream preprocessing as in the fitting run.

## Data

For NPZ input, supply `training` and `test` as finite numeric arrays of shape `(time, features)` or `(time,)`. Scoring requires only `test`. Optionally add one of the following.

- `idx_anomaly_test` contains zero-based anomaly positions relative to the test array.
- `test_labels` contains one binary label per test row.

For prepared numeric CSVs, use headers and identical feature names and order. Omit timestamps and target columns from both feature files. Use a separate one-column binary label CSV with a header, or omit it for unlabeled data. The default separator is a semicolon. For comma-separated files add `--delimiter ","`.

```bash
python -m atraf train --train-csv train.csv --test-csv test.csv --labels-csv labels.csv --window 100 --latent 25 --output runs/industrial
```

The repository contains access notes for [SWaT](dataset/SWAT.txt) and [HAI](dataset/HAI.txt). Their raw data are external. Keep input rows in time order and resolve missing values using only fitting data or past observations. Split different machines or disconnected runs before forming windows.

### Bundled splits

The 14 NPZ files provide **13 distinct series**. The signals in `gesture.npz` match `ann_gun_CentroidA.npz`. The loader warns and rebases negative test indices only when the raw test prefix and original annotations verify the offset. Both files then mark samples 2071 through 2809 inclusive. Count this series once in aggregate results.

For ECG 3–8 and the two gesture files, the supplied test segment precedes the training segment in the raw recording. These are offline evaluations. A prospective evaluation requires a fresh chronological split, training-only preprocessing and a later unseen test period.

## What the score means

1. **Split before windowing.** Reserve the final 20% of the supplied training rows for threshold calibration. Fit per-feature means and standard deviations on the earlier rows, using scale 1 for constant features. No window crosses the boundary. Each split needs a full window and calibration needs at least two windows.
2. **Fit in two stages.** Train the autoencoder on standardized windows using mean squared error (MSE). The linear decoder can reproduce negative values. Freeze the encoder in evaluation mode, then train the reconstructor using only the hidden latent positions as targets. The middle tokens are zeroed and excluded as attention keys. With 100 tokens the hidden interval is `[40, 60)`. The dense encoder mixes raw times, so this is a latent reconstruction task.
3. **Choose a score in advance.** The default `--score-space latent` measures MSE on hidden tokens. With `--score-space decoded`, the network replaces those tokens with its predictions, decodes the completed sequence and measures MSE over the entire standardized input window. Both modes use the same two training objectives.
4. **Calibrate on the reserved scores.** The default threshold is the empirical 95th percentile using NumPy's `higher` convention. Set `--q` to specify the upper tail fraction. The optional `--method kqp` uses Gaussian-smoothed order statistics with weights normalized over the available probability range. Overlapping windows are dependent. The requested tail fraction gives no guarantee on future false alarms.
5. **Score chronologically.** Every full window produces one score, including the final partial batch. An alarm occurs only when the score exceeds the fixed threshold. Test labels enter evaluation only. No test-label threshold search or expansion of detections is performed.

Use `--model transformer` for an attention-only stack. The embedding width is independent of the channel count so univariate inputs retain a nontrivial representation through LayerNorm. Training can cache frozen tokens in host memory up to `--cache-mb` MiB (default 128). With `--cache-mb 0` or larger datasets the encoder runs once per training batch. Scoring transfers contiguous chunks before unfolding windows and uses batched inference without gradients.

### Interpreting the metrics

For window width W and test length T, the first available decision is at sample W − 1 and there are T − W + 1 scores. **Endpoint metrics** compare each alarm with the label at its decision time. **Window metrics** compare it with the presence of any anomaly anywhere in the window. A single event can contribute many positive windows. Neither metric is an event count. ROC AUC uses continuous scores with half credit for ties and is null for a single class. Undefined precision, recall and F1 are reported as zero.

## Verification

```bash
python -m unittest discover -s tests -v
python -m benchmarks.check_datasets
python -m benchmarks.check_datasets --score-space decoded
python -m benchmarks.benchmark
```

The dataset checks fit one epoch per stage, validate window counts and verify that checkpoint replay gives identical CPU scores. The microbenchmark compares scalar and batched MSE and scalar and vectorized KQp on synthetic data, with an agreement check before timing. These measurements cover individual operations only.

[Validation notes](VALIDATION.md) include an illustrative ECG 1 run, both scoring rules and their limitations.

## Origins

ATRAF builds on [Anomaly Detection with Transformer Encoder](https://github.com/cptjack00/Anomaly-Detection-with-Transformer-Encoder) and the notebook adaptation of The Annotated Transformer. For decentralized FATRAF experiments, see [customized-FedML](https://github.com/dann20/customized-FedML).
