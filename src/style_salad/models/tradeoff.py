"""Loss-conditional style/content trade-off (the "alpha" model).

A single model is trained for every preference alpha in [alpha_min, alpha_max]: alpha weights
the style objective and (1 - alpha) the content objective, and the same alpha is fed to the
network through ``TradeoffConditioner``, so at inference time alpha selects the trade-off.
"""
import math

import torch
import torch.nn as nn


def alpha_tensor(value, batch_size, device, low=0.0, high=1.0):
    """A scalar or a [batch_size] vector of alphas -> validated float32 tensor [batch_size]."""
    alpha = torch.as_tensor(value, device=device, dtype=torch.float32)
    if alpha.ndim == 0:
        alpha = alpha.expand(batch_size)
    if alpha.shape != (batch_size,):
        raise ValueError(f"alpha must be a scalar or a vector of shape ({batch_size},).")
    if not torch.isfinite(alpha).all() or (alpha < low).any() or (alpha > high).any():
        raise ValueError(f"alpha must be finite and within [{low}, {high}].")
    return alpha


class TradeoffConditioner(nn.Module):
    """Add a learned embedding of (alpha, 1 - alpha) to the style vector fed to the HyperLoRAs.

    The last layer starts at zero, so a warm-started baseline model is initially unchanged.

    Config keys (model.loss_conditional): alpha_min, alpha_max, eval_alpha (validation),
    inference_alpha (generation default), hidden_dim.
    """

    def __init__(self, style_dim, config):
        super().__init__()
        self.low = float(config.get("alpha_min", 0.0))
        self.high = float(config.get("alpha_max", 1.0))
        self.eval_alpha = float(config.get("eval_alpha", 0.5))
        self.inference_alpha = float(config.get("inference_alpha", 0.5))
        if not 0.0 <= self.low < self.high <= 1.0:
            raise ValueError("Require 0 <= alpha_min < alpha_max <= 1.")
        if not all(math.isfinite(x) and self.low <= x <= self.high
                   for x in (self.eval_alpha, self.inference_alpha)):
            raise ValueError("eval_alpha and inference_alpha must lie in the training interval.")
        hidden_dim = int(config.get("hidden_dim", 64))
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, style_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def resolve(self, batch_size, device, value=None, training=False):
        """The alphas to use: uniform samples while training, else ``value`` or ``eval_alpha``."""
        if value is None and training:
            return torch.rand(batch_size, device=device) * (self.high - self.low) + self.low
        if value is None:
            value = self.eval_alpha
        return alpha_tensor(value, batch_size, device, self.low, self.high)

    def forward(self, style, alpha):
        coefficients = torch.stack((alpha, 1.0 - alpha), dim=-1)
        # Not re-normalized: normalization could erase the preference magnitude.
        return style + self.net(coefficients).to(style.dtype)


def masked_latent_mse(pred, target, mask):
    """Per-sample float32 MSE over valid latent frames; padding never changes the denominator."""
    valid = mask[:, :, None, None].to(torch.float32)
    numerator = ((pred.float() - target.float()).square() * valid).sum(dim=(1, 2, 3))
    denominator = valid.sum(dim=(1, 2, 3)) * pred.shape[2] * pred.shape[3]
    return numerator / denominator.clamp_min(1.0)
