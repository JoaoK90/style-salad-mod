"""Style encoder: SALAD latent sequence -> one style vector per motion."""
import torch.nn as nn

VAE_LATENT_DIM = 32


class StyleMLP(nn.Module):
    """A per-token MLP followed by a masked mean over time and the 7 latent body parts.

    The output is NOT normalized; callers apply ``F.normalize`` where they need a unit vector
    (style guidance deliberately compares the raw output with a normalized target).

    Config keys: ``style_dim``. Other keys in the experiment YAML files
    (``class``, ``dropout``, ``num_layers``, ``block``) are not used.
    """

    def __init__(self, config):
        super().__init__()
        style_dim = int(config["style_dim"])
        self.mlp = nn.Sequential(
            nn.Linear(VAE_LATENT_DIM, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim),
        )

    def forward(self, latent, mask):
        """latent [B, T, 7, 32], mask [B, T] (True = valid frame) -> style [B, style_dim]."""
        style = self.mlp(latent)
        valid = mask[:, :, None, None].to(style.dtype)
        style = style * valid
        return style.sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1e-5)
