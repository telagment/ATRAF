# ATRAF 2.0 validation

## Scope

All 26 tests passed on CPU. Both scoring modes completed one epoch per stage on all 14 bundled NPZ archives, including 13 distinct series. Each run checked the number of windows and compared every score and the threshold before and after checkpoint reload. The notebook's six code cells also ran in order in IPython and rendered both figures.

The checks covered shuffled training versus ordered scoring, a partial last batch, calibration isolation, single-class labels, masking through residual connections, cached versus uncached encoding, CSV feature order, and unlabeled inference. Reversing all-zero test labels to all-one labels left the threshold, scores and alarms unchanged. A change to future rows left past scores unchanged.

The environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and PyTorch 2.16.0+cpu. The CSV tests used synthetic data. CUDA, external industrial datasets and hosted Colab sessions remain unverified.

## ECG 1 example

These exploratory runs show why the scoring rule and the label convention must accompany a metric. The decoded option was added after examining the latent run. An independent comparison would require fresh evaluation data. Both runs used seed 42, two CPU threads, ten epochs per stage, window width 200, 100 latent tokens and the same training losses. The input split contains 1,466 fitting rows, 367 calibration rows and 1,841 test rows. The resulting window counts are 1,267, 168 and 1,642 respectively.

```bash
python -m atraf train --data dataset/ecg_1.npz --output runs/latent --score-space latent --device cpu
python -m atraf train --data dataset/ecg_1.npz --output runs/decoded --score-space decoded --device cpu
```

Each score uses the 95th percentile of its own calibration windows. The latent threshold was 1.233825 and the decoded threshold was 0.206938. The runs produced 132 and 712 alarms respectively. Precision, recall, F1 and ROC AUC were cross-checked against scikit-learn on the saved outputs.

| Score | Ground truth | TP | FP | FN | TN | Precision | Recall | F1 | ROC AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Latent | Endpoint | 5 | 127 | 264 | 1246 | 0.0379 | 0.0186 | 0.0249 | 0.5330 |
| Latent | Window overlap | 51 | 81 | 417 | 1093 | 0.3864 | 0.1090 | 0.1700 | 0.5915 |
| Decoded | Endpoint | 259 | 453 | 10 | 920 | 0.3638 | 0.9628 | 0.5280 | 0.9722 |
| Decoded | Window overlap | 423 | 289 | 45 | 885 | 0.5941 | 0.9038 | 0.7169 | 0.9436 |

ECG 1 contains one annotated interval of 269 points. It intersects 468 windows. The decoded detector raised 453 alarms at endpoints outside the annotation. Some of these windows still overlap the interval. The high recall therefore comes with a substantial false-alarm burden. No labels were used to select the threshold or to expand detections.

## Component timing

`python -m benchmarks.benchmark` checks numerical agreement on synthetic inputs before timing each implementation. One CPU run used a single PyTorch thread, 1,642 windows, batches of 64 and the median of seven repetitions. The scalar KQp reference and vectorized routine both normalize their Gaussian weights at the boundaries.

| Operation | Scalar loop | Vectorized |
| --- | ---: | ---: |
| Masked MSE | 33.456 ms | 0.455 ms |
| KQp at q = 0.1 | 134.611 ms | 0.098 ms |

These timings exclude training, model forward passes and data loading. The default empirical quantile does not call KQp. Timing, optimization trajectories and floating-point results can vary with hardware, thread count and package versions.
