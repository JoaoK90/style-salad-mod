"""The frozen SALAD denoiser, extended with trainable HyperLoRA adapters in every FiLM layer."""
import os

import torch
import torch.nn as nn

from salad.models.denoiser.clip import FrozenCLIPTextEncoder
from salad.models.denoiser.embedding import PositionalEmbedding, TimestepEmbedding
from style_salad.models.transformer import SkipTransformer, StyleTokens


class InputProcess(nn.Module):
    def __init__(self, in_features, latent_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(in_features, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )

    def forward(self, x):
        return self.layers(x)


class OutputProcess(nn.Module):
    def __init__(self, latent_dim, out_features):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, out_features),
        )

    def forward(self, x):
        return self.layers(x)


class HyperLoRADenoiser(nn.Module):
    """Predict the diffusion velocity of a VAE latent from (timestep, text, style).

    All SALAD weights are loaded from ``net_best_fid.tar`` and frozen; the only trainable
    parameters are the HyperLoRA heads, i.e. the parameters the SALAD checkpoint does not have.
    With ``style=None`` the network is exactly the original SALAD denoiser.
    """

    def __init__(self, lora_config, opt, vae_dim, style_attention=None, gates=None):
        super().__init__()
        latent_dim = opt.latent_dim
        clip_dim = 512 if opt.clip_version == "ViT-B/32" else 768  # ViT-L/14
        self.input_process = InputProcess(vae_dim, latent_dim)
        self.output_process = OutputProcess(latent_dim, vae_dim)
        self.timestep_emb = TimestepEmbedding(latent_dim)
        self.clip_model = FrozenCLIPTextEncoder(opt)
        self.word_emb = nn.Linear(clip_dim, latent_dim)
        self.pos_emb = PositionalEmbedding(latent_dim, opt.dropout)
        self.transformer = SkipTransformer(lora_config, opt, style_attention, gates)
        self.style_token_proj = None
        self.cross_norm = bool(style_attention and style_attention.get("cross_norm"))
        # hybrid (S2): HyperLoRA FiLM on the style vector AND cross-attention to style tokens
        self.hybrid = bool(style_attention) and lora_config is not None
        self.uses_gates = gates is not None
        if style_attention:
            style_dim = int(style_attention.get("style_dim", 256))
            self.style_token_proj = nn.Sequential(nn.Linear(style_dim, latent_dim), nn.LayerNorm(latent_dim))
            self.style_part_emb = nn.Parameter(torch.zeros(7, latent_dim))
        self._load_salad_weights(opt)

    def _load_salad_weights(self, opt):
        path = os.path.join(opt.checkpoints_dir, opt.dataset_name, opt.name, "model", "net_best_fid.tar")
        print(f"Loading SALAD denoiser {opt.name}")
        salad_state = torch.load(path, map_location="cpu")["denoiser"]
        self.load_state_dict(salad_state, strict=False)
        new_parameters = set(self.state_dict()) - set(salad_state)
        for name, param in self.named_parameters():
            param.requires_grad = name in new_parameters and not name.startswith("clip_model.")

        without_clip = [p for name, p in self.named_parameters() if not name.startswith("clip_model.")]
        trainable = sum(p.numel() for p in without_clip if p.requires_grad)
        print(f"Trainable denoiser parameters: {trainable}/{sum(p.numel() for p in without_clip)}")

    def style_tokens(self, tokens, mask, vector=None):
        """StyleMLP tokens [B, T, 7, S] and frame mask [B, T] -> StyleTokens [B, T*7, D]
        (cross-normalization models: [B, 7, D], the time-pooled tokens of each body part).
        ``vector`` [B, S]: unit style for the HyperLoRAs / gates of hybrid models."""
        B, T, J, _ = tokens.shape
        if self.cross_norm:
            valid = mask[:, :, None, None].to(tokens.dtype)
            pooled = (tokens * valid).sum(1) / valid.sum(1).clamp(min=1e-5)
            projected = self.style_token_proj(pooled) + self.style_part_emb[None]
            return StyleTokens(projected, torch.ones(B, J, dtype=torch.bool, device=tokens.device), vector=vector)
        projected = self.style_token_proj(tokens) + self.style_part_emb[None, None]
        return StyleTokens(projected.reshape(B, T * J, -1), mask.repeat_interleave(J, dim=1), vector=vector)

    def set_cross_norm_gamma(self, gamma):
        """Inference-time gamma of the StyleMotif cross-normalization (S5)."""
        self.transformer.cross_norm_gamma = float(gamma)

    def set_style_scale(self, scale):
        """Inference-time strength of the style cross-attention (lambda)."""
        for module in self.modules():
            if module.__class__.__name__ == "StyleCrossAttention":
                module.scale = float(scale)

    def encode_text(self, texts):
        """Captions -> (word_emb [B, N, D], token_mask [B, N]; True = real token)."""
        word_emb, token_mask, _ = self.clip_model.encode_text(texts)
        return self.word_emb(word_emb), token_mask

    def forward(self, x, timesteps, word_emb, token_mask, len_mask, style=None, style_mask=None):
        """Predict the velocity.

        x [B, T, 7, vae_dim] noisy latent, timesteps [B], word_emb [B, N, D], token_mask [B, N],
        len_mask [B, T] (True = valid frame), style [B, S] or None, style_mask [B] or None.
        Returns [B, T, 7, vae_dim].
        """
        x = self.input_process(x)
        B, T, J, D = x.size()
        timestep_emb = self.timestep_emb(timesteps).expand(B, D)
        x = self.pos_emb(x.reshape(B, T * J, D)).reshape(B, T, J, D)
        x = self.transformer(
            x, timestep_emb, word_emb,
            sa_mask=~len_mask.repeat_interleave(J, dim=0),
            ca_mask=~token_mask,
            style=style,
            style_mask=style_mask,
        )
        return self.output_process(x)
