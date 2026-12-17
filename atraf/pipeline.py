"""Train two ATRAF stages and calibrate without consulting the test split."""

from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .data import features, windows
from .metrics import kqp
from .models import (
    create_fnet_hybrid,
    make_autoencoder_model,
    make_encoder,
    make_transformer_model,
)


@dataclass(frozen=True)
class Config:
    window: int = 200
    latent: int = 100
    model: str = "hybrid"
    score_space: str = "latent"
    layers: int = 2
    width: int = 16
    heads: int = 1
    dropout: float = 0.1
    auto_epochs: int = 10
    epochs: int = 10
    batch_size: int = 64
    calibration: float = 0.2
    q: float = 0.05
    method: str = "quantile"
    cache_mb: int = 128
    seed: int = 42

    def __post_init__(self):
        if not self.window > self.latent >= 3:
            raise ValueError("expected window > latent >= 3")
        if self.score_space not in ("latent", "decoded"):
            raise ValueError("score_space must be latent or decoded")
        if self.model not in ("hybrid", "transformer") or self.layers < 1:
            raise ValueError("select hybrid or transformer with a positive layer count")
        if self.model == "hybrid" and self.layers < 2:
            raise ValueError("hybrid requires attention and at least one Fourier layer")
        if self.width < 2 or self.heads < 1 or self.width % self.heads:
            raise ValueError(
                "width must be >= 2 and divisible by a positive head count"
            )
        if (
            not 0 <= self.dropout < 1
            or min(self.batch_size, self.epochs, self.auto_epochs) < 1
        ):
            raise ValueError(
                "expected dropout in [0, 1), positive batch size and epochs"
            )
        if not (0 < self.calibration < 1 and 0 < self.q < 1):
            raise ValueError("calibration and q must be strictly between 0 and 1")
        if self.method not in ("quantile", "kqp") or self.cache_mb < 0:
            raise ValueError("use quantile or kqp and a nonnegative cache size")


class Detector(nn.Module):
    """A fitted detector keeps the decoder only for decoded signal scoring."""

    def __init__(self, config, channels, columns=None, *, autoencoder=None):
        super().__init__()
        self.config = config
        self.channels = channels
        self.columns = columns
        self.register_buffer("center", torch.zeros(channels))
        self.register_buffer("scale", torch.ones(channels))
        if autoencoder is None and config.score_space == "decoded":
            autoencoder = make_autoencoder_model(
                config.window, config.latent, channels, config.dropout
            )
        self.encoder = (
            autoencoder.encoder
            if autoencoder is not None
            else make_encoder(config.window, config.latent, channels, config.dropout)
        )
        self.decoder = autoencoder.decoder if config.score_space == "decoded" else None
        factory = (
            create_fnet_hybrid if config.model == "hybrid" else make_transformer_model
        )
        self.reconstructor = factory(
            config.layers,
            config.width,
            config.latent,
            h=config.heads,
            dropout=config.dropout,
            channels=channels,
        )
        # The dense encoder mixes raw times. These are latent token indices.
        edge = 2 * config.latent // 5
        self.hidden = slice(edge, config.latent - edge)
        visible = torch.ones(1, 1, 1, config.latent, dtype=torch.bool)
        visible[..., self.hidden] = False
        self.register_buffer("visible", visible, persistent=False)
        self.threshold = None

    def predict_hidden(self, z):
        masked = z.masked_fill(~self.visible.view(1, -1, 1), 0.0)
        return self.reconstructor(masked, self.visible)[:, self.hidden]

    def errors(self, z):
        difference = self.predict_hidden(z) - z[:, self.hidden]
        return difference.square().mean(dim=(1, 2))

    def forward(self, batch):
        """Score standardized windows. Only the missing latent tokens are replaced."""
        z = self.encoder(batch)
        if self.decoder is None:
            return self.errors(z)
        restored = z.clone()
        restored[:, self.hidden] = self.predict_hidden(z)
        return (self.decoder(restored) - batch).square().mean(dim=(1, 2))

    @torch.inference_mode()
    def score(self, series):
        """One score for each full window in chronological order."""
        self.eval()
        series = features(series)
        if series.shape[1] != self.channels:
            raise ValueError(f"checkpoint expects {self.channels} feature columns")
        width = self.config.window
        count = len(series) - width + 1
        if count <= 0:
            raise ValueError(f"test series requires at least {width} samples")
        raw = torch.from_numpy(series)
        scores = torch.empty(count, device=self.center.device)
        for start in range(0, count, self.config.batch_size):
            stop = min(start + self.config.batch_size, count)
            # Transfer a contiguous chunk before expanding overlapping windows.
            chunk = raw[start : stop + width - 1].to(self.center.device)
            normalized = (chunk - self.center) / self.scale
            batch = normalized.unfold(0, width, 1).transpose(1, 2)
            scores[start:stop] = self(batch)
        result = scores.cpu().numpy().astype(np.float64)
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite anomaly scores")
        return result

    def save(self, path):
        if self.threshold is None:
            raise ValueError("detector has not been calibrated")
        torch.save(
            {
                "format": 1,
                "config": asdict(self.config),
                "channels": self.channels,
                "columns": self.columns,
                "state": self.state_dict(),
                "threshold": self.threshold,
            },
            path,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != 1:
            raise ValueError("unsupported checkpoint format")
        model = cls(
            Config(**checkpoint["config"]),
            checkpoint["channels"],
            checkpoint["columns"],
        )
        model.load_state_dict(checkpoint["state"])
        model.threshold = float(checkpoint["threshold"])
        if not np.isfinite(model.threshold):
            raise ValueError("invalid checkpoint threshold")
        return model.to(device).eval()


def _optimize(model, samples, batch_size, epochs, batch_loss):
    model.train()
    optimizer = torch.optim.Adam(model.parameters())
    losses = []
    for _ in range(epochs):
        total = torch.zeros((), device=next(model.parameters()).device)
        for indices in torch.randperm(len(samples)).split(batch_size):
            batch = samples[indices].to(total.device)
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(batch)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(indices)
        average = total.item() / len(samples)
        if not np.isfinite(average):
            raise FloatingPointError("nonfinite training loss")
        losses.append(average)
    return losses


@torch.no_grad()
def _encode(detector, samples):
    config = detector.config
    shape = (len(samples), config.latent, detector.channels)
    if np.prod(shape) * 4 > config.cache_mb * 1024**2:
        return None
    cache = torch.empty(shape, dtype=torch.float32)
    for source, target in zip(
        samples.split(config.batch_size), cache.split(config.batch_size)
    ):
        target.copy_(detector.encoder(source.to(detector.center.device)))
    return cache


def _fit_autoencoder(samples, config, channels, device):
    autoencoder = make_autoencoder_model(
        config.window, config.latent, channels, config.dropout
    ).to(device)
    auto_loss = _optimize(
        autoencoder,
        samples,
        config.batch_size,
        config.auto_epochs,
        lambda x: nn.functional.mse_loss(autoencoder(x), x),
    )
    autoencoder.zero_grad(set_to_none=True)
    return autoencoder.eval().requires_grad_(False), auto_loss


def fit(training, config, device="cpu", *, columns=None):
    """Reserve a raw calibration suffix before fitting normalization or windows."""
    training = features(training)
    boundary = int(len(training) * (1 - config.calibration))
    prefix, calibration = training[:boundary], training[boundary:]
    if len(prefix) < config.window or len(calibration) <= config.window:
        raise ValueError(
            "need a full fitting window and at least two calibration windows"
        )
    torch.manual_seed(config.seed)
    channels = training.shape[1]
    center = prefix.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = prefix.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale == 0] = 1
    samples = windows((prefix - center) / scale, config.window)
    autoencoder, auto_loss = _fit_autoencoder(samples, config, channels, device)
    detector = Detector(config, channels, columns, autoencoder=autoencoder).to(device)
    del autoencoder
    detector.center.copy_(torch.from_numpy(center))
    detector.scale.copy_(torch.from_numpy(scale))

    cache = _encode(detector, samples)

    def masked_loss(batch):
        # The target is detached in both paths. No duplicate encoder forward.
        z = detector.encoder(batch) if cache is None else batch
        return detector.errors(z).mean()

    reconstruction_loss = _optimize(
        detector.reconstructor,
        samples if cache is None else cache,
        config.batch_size,
        config.epochs,
        masked_loss,
    )
    calibration_scores = detector.score(calibration)
    if config.method == "quantile":
        detector.threshold = float(
            np.quantile(calibration_scores, 1 - config.q, method="higher")
        )
    else:
        detector.threshold = kqp(calibration_scores, config.q)
    history = {
        "fit_rows": boundary,
        "fit_windows": len(samples),
        "calibration_rows": len(calibration),
        "calibration_windows": len(calibration_scores),
        "cached": cache is not None,
        "autoencoder_loss": auto_loss,
        "reconstruction_loss": reconstruction_loss,
    }
    return detector, history
