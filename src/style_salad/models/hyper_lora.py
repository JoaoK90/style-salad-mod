"""HyperLoRA: a hypernetwork that turns a style embedding into a low-rank weight update."""
import math

import torch.nn as nn


class HyperLoRA(nn.Module):
    """Predict per-sample low-rank factors ``A`` and ``B`` from a style embedding.

    The adapted layer computes ``W x + scale * B (A x)``:
        A: [batch, rank, in_dim]    B: [batch, out_dim, rank]

    ``head_B`` starts at zero, so an untrained adapter leaves the frozen layer unchanged.

    Config keys: ``rank``, ``scale``, ``style_dim``, ``in_dim``, ``out_dim`` and the optional
    ``hidden_dim`` (defaults to ``style_dim``). Other keys found in the experiment YAML files
    (``class``, ``num_layers``, ``block``) are not used.
    """

    def __init__(self, config):
        super().__init__()
        self.rank = int(config["rank"])
        self.scale = float(config["scale"])
        self.in_dim = int(config["in_dim"])
        self.out_dim = int(config["out_dim"])
        style_dim = int(config["style_dim"])
        hidden_dim = int(config.get("hidden_dim", style_dim))

        self.project = nn.Sequential(
            nn.Linear(style_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, style_dim),
        )
        self.head_A = _head(style_dim, self.rank * self.in_dim)
        self.head_B = _head(style_dim, self.out_dim * self.rank)

        nn.init.kaiming_uniform_(self.head_A[-1].weight, a=math.sqrt(5))
        nn.init.zeros_(self.head_A[-1].bias)
        nn.init.zeros_(self.head_B[-1].weight)
        nn.init.zeros_(self.head_B[-1].bias)

    def forward(self, style):
        """style [batch, style_dim] -> (A [batch, rank, in_dim], B [batch, out_dim, rank])."""
        batch_size = style.shape[0]
        projected = self.project(style)
        A = self.head_A(projected).view(batch_size, self.rank, self.in_dim)
        B = self.head_B(projected).view(batch_size, self.out_dim, self.rank)
        return A, B


def _head(style_dim, out_features):
    return nn.Sequential(
        nn.LayerNorm(style_dim),
        nn.Linear(style_dim, style_dim),
        nn.GELU(),
        nn.Linear(style_dim, out_features),
    )
