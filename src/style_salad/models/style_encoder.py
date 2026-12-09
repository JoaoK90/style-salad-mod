"""Style encoder: SALAD latent sequence -> one style vector per motion (and per-token features)."""
import torch.nn as nn
import torch.nn.functional as F

VAE_LATENT_DIM = 32


class StyleMLP(nn.Module):
    """A per-token MLP, optional temporal convolutions, then a masked mean over time and the 7
    latent body parts.

    The output is NOT normalized; callers apply ``F.normalize`` where they need a unit vector.

    Config keys: ``style_dim``; optional ``hidden_dim`` (default ``style_dim``) and
    ``temporal_layers`` (default 0): residual 1D convolutions over time (kernel 3, per body part)
    after the MLP, so the encoder sees rhythm and dynamics, not only per-frame poses. Other keys
    in the experiment YAML files (``class``, ``dropout``, ``num_layers``, ``block``) are not used.
    """

    def __init__(self, config):
        super().__init__()
        style_dim = int(config["style_dim"])
        hidden_dim = int(config.get("hidden_dim", style_dim))
        self.mlp = nn.Sequential(
            nn.Linear(VAE_LATENT_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, style_dim),
        )
        layers = int(config.get("temporal_layers", 0))
        self.temporal = nn.ModuleList(nn.Conv1d(style_dim, style_dim, kernel_size=3, padding=1)
                                      for _ in range(layers)) if layers else None

    def tokens(self, latent, mask):
        """latent [B, T, 7, 32], mask [B, T] -> per-token features [B, T, 7, style_dim] (zero on padding)."""
        valid = mask[:, :, None, None].to(latent.dtype)
        style = self.mlp(latent) * valid
        if self.temporal is not None:
            B, T, J, S = style.shape
            x = style.permute(0, 2, 3, 1).reshape(B * J, S, T)
            frame_valid = mask[:, None, :].repeat_interleave(J, dim=0).to(x.dtype)
            for conv in self.temporal:
                x = (x + conv(F.relu(x))) * frame_valid
            style = x.reshape(B, J, S, T).permute(0, 3, 1, 2)
        return style

    def pool(self, tokens, mask):
        valid = mask[:, :, None, None].to(tokens.dtype)
        return (tokens * valid).sum(dim=(1, 2)) / valid.sum(dim=(1, 2)).clamp(min=1e-5)

    def forward(self, latent, mask):
        """latent [B, T, 7, 32], mask [B, T] (True = valid frame) -> style [B, style_dim]."""
        return self.pool(self.tokens(latent, mask), mask)
