"""Loss-conditional style modulation and checkpoint validation."""

import math

import torch
import torch.nn as nn


def alpha_tensor(value, batch_size, device, low=0.0, high=1.0):
    alpha = torch.as_tensor(value, device=device, dtype=torch.float32)
    if alpha.ndim == 0:
        alpha = alpha.expand(batch_size)
    if alpha.shape != (batch_size,):
        raise ValueError(f"alpha must be a scalar or a vector of shape ({batch_size},).")
    if not torch.isfinite(alpha).all() or (alpha < low).any() or (alpha > high).any():
        raise ValueError(f"alpha must be finite and within [{low}, {high}].")
    return alpha


class TradeoffConditioner(nn.Module):
    """Add a learned preference embedding before the HyperLoRA networks.

    The zero-initialized residual preserves the warm-start model initially.
    Its input is also the coefficient used to combine the auxiliary losses.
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
        self.net = nn.Sequential(
            nn.Linear(2, int(config.get("hidden_dim", 64))),
            nn.SiLU(),
            nn.Linear(int(config.get("hidden_dim", 64)), style_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def resolve(self, batch_size, device, value=None, training=False):
        if value is None and training:
            return torch.rand(batch_size, device=device) * (self.high - self.low) + self.low
        if value is None:
            value = self.eval_alpha
        return alpha_tensor(value, batch_size, device, self.low, self.high)

    def forward(self, style, alpha):
        coefficients = torch.stack((alpha, 1.0 - alpha), dim=-1)
        # Do not normalize afterward: normalization could erase preference magnitude.
        return style + self.net(coefficients).to(style.dtype)


def load_adaptation_state(model, state, allow_new_conditioner=False):
    """Load saved adaptation weights without silently losing a learned control.

    Legacy checkpoints may initialize a NEW conditional experiment only. Generation
    of a conditional model requires its saved conditioner parameters.
    """
    prefix = "tradeoff_conditioner."
    conditional = getattr(model, "tradeoff_conditioner", None) is not None
    if not conditional and any(key.startswith(prefix) for key in state):
        raise ValueError("This checkpoint needs model.loss_conditional.enabled: true.")
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    missing = expected - state.keys()
    allowed = {key for key in missing if key.startswith(prefix)} if allow_new_conditioner else set()
    if missing - allowed:
        names = ", ".join(sorted(missing - allowed)[:6])
        raise ValueError(f"Incomplete adaptation checkpoint; missing parameters: {names}")
    return model.load_state_dict(state, strict=False)


def masked_latent_mse(pred, target, mask):
    """One float32 error per sample; padding never changes its denominator."""
    valid = mask[:, :, None, None].to(torch.float32)
    numerator = ((pred.float() - target.float()).square() * valid).sum(dim=(1, 2, 3))
    denominator = valid.sum(dim=(1, 2, 3)) * pred.shape[2] * pred.shape[3]
    return numerator / denominator.clamp_min(1.0)
