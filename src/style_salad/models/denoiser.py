"""The frozen SALAD denoiser, extended with trainable HyperLoRA adapters in every FiLM layer."""
import os

import torch
import torch.nn as nn

from salad.models.denoiser.clip import FrozenCLIPTextEncoder
from salad.models.denoiser.embedding import PositionalEmbedding, TimestepEmbedding
from style_salad.models.transformer import SkipTransformer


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

    def __init__(self, lora_config, opt, vae_dim):
        super().__init__()
        latent_dim = opt.latent_dim
        clip_dim = 512 if opt.clip_version == "ViT-B/32" else 768  # ViT-L/14
        self.input_process = InputProcess(vae_dim, latent_dim)
        self.output_process = OutputProcess(latent_dim, vae_dim)
        self.timestep_emb = TimestepEmbedding(latent_dim)
        self.clip_model = FrozenCLIPTextEncoder(opt)
        self.word_emb = nn.Linear(clip_dim, latent_dim)
        self.pos_emb = PositionalEmbedding(latent_dim, opt.dropout)
        self.transformer = SkipTransformer(lora_config, opt)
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
