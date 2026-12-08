"""Text2StylizedMotion: frozen SALAD + a style encoder + HyperLoRA adapters (+ optional alpha control).

Shapes: B batch, F motion frames (263 features each), T = F / 4 latent frames, 7 latent body
parts, 32 latent features, S style dimension.

Training (``forward``): encode a clip with the frozen VAE, take the style of its partner clip
(same style, adjacent in the batch), noise the latent and predict the velocity with the
style-modulated denoiser.

Sampling (``generate``): DDIM with 3-branch classifier-free guidance
    v = v_uncond + text_weight * (v_text - v_uncond) + style_weight * (v_style - v_text)
plus, when ``style_guidance > 0``, one gradient step per timestep that pulls the style of the
predicted clean latent towards the reference style:
    z <- z - style_guidance * schedule(step) * grad_z [1 - cos(StyleMLP(x0_hat) / |.|, s_ref)]
The gradient is NOT normalized, so ``style_guidance`` sets the step size (a gradual strength)
and ``schedule`` (``model.style_guidance_schedule``) restricts or shapes it over the steps.
"""
import os
from copy import deepcopy
from dataclasses import dataclass
from typing import Optional

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDIMScheduler
from tqdm import tqdm

from salad.models.vae.model import VAE
from salad.utils.get_opt import get_opt
from style_salad.models.denoiser import HyperLoRADenoiser
from style_salad.models.style_encoder import StyleMLP
from style_salad.models.tradeoff import TradeoffConditioner, masked_latent_mse

DEFAULT_DENOISER_OPT = "checkpoints/t2m/t2m_denoiser_vpred_vaegelu/opt.txt"
DEFAULT_VAE_OPT = "checkpoints/t2m/t2m_vae_gelu/opt.txt"


def frames_to_mask(num_frames):
    """Lengths [B] -> mask [B, max(lengths)], True on valid frames."""
    max_frames = torch.max(num_frames)
    return torch.arange(max_frames, device=num_frames.device).expand(len(num_frames), max_frames) \
        < num_frames.unsqueeze(1)


@dataclass
class TradeoffTerms:
    """Per-sample objectives of the loss-conditional model."""
    alpha: torch.Tensor          # [B] preference: weight of the style objective
    style_error: torch.Tensor    # [B] 1 - cos(teacher style of the prediction, of the partner clip)
    content_error: torch.Tensor  # [B] MSE to the clean latent predicted by plain SALAD (no style)
    content_valid: torch.Tensor  # [B] False where the caption was dropped


@dataclass
class TrainingOutputs:
    pred: torch.Tensor          # [B, T, 7, 32] predicted velocity (zero on padding)
    latent: torch.Tensor        # [B, T, 7, 32] clean latent z0
    noise: torch.Tensor         # [B, T, 7, 32]
    timesteps: torch.Tensor     # [B]
    style: torch.Tensor         # [B, S] unit style of each sample's own clip
    style_label: torch.Tensor   # [B]
    tradeoff: Optional[TradeoffTerms] = None


@dataclass
class SamplingContext:
    """Everything that stays fixed during the reverse diffusion of one batch."""
    scheduler: DDIMScheduler         # private copy set to this run's steps: sampling never changes the model
    timesteps: torch.Tensor          # DDIM timesteps, from noisy to clean
    len_mask: torch.Tensor           # [B, T] valid latent frames of the output
    motion_len_mask: torch.Tensor    # [B, F] valid frames of the output
    style: torch.Tensor              # [B, S] unit reference style: the target of style guidance
    conditioned_style: torch.Tensor  # [B, S] style fed to the HyperLoRAs (after the alpha conditioner)
    alpha: Optional[torch.Tensor]    # [B] or None
    word_emb: torch.Tensor           # [3B, N, D] text features of the (uncond, text, text+style) branches
    token_mask: torch.Tensor         # [3B, N]
    z_shape: tuple                   # (B, T, 7, 32)


class Text2StylizedMotion(nn.Module):
    """``config`` is the ``model`` section of an experiment YAML file.

    Build the real model with ``from_config``; the constructor only assembles given parts
    (which is what the unit tests use).
    """

    def __init__(self, config, vae, style_encoder, denoiser, scheduler, tradeoff_conditioner=None):
        super().__init__()
        self.text_drop = float(config["text_drop"])
        self.text_weight = config["text_weight"]
        self.style_weight = config["style_weight"]
        self.style_guidance = float(config.get("style_guidance", 0.1))
        self.style_guidance_schedule = GuidanceSchedule.from_config(config.get("style_guidance_schedule"))
        self.recompute_v_guided = bool(config.get("recompute_v_guided", False))
        self.vae = vae
        self.style_encoder = style_encoder
        self.denoiser = denoiser
        self.tradeoff_conditioner = tradeoff_conditioner
        self.style_teacher = None  # frozen copy of the style encoder, see initialize_style_teacher()
        self.scheduler = scheduler

    @classmethod
    def from_config(cls, config, device=None):
        """Load SALAD and build the adapters. Construction order fixes the random initial weights."""
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        opt = get_opt(config.get("denoiser_opt_path", DEFAULT_DENOISER_OPT), device)
        vae_opt = get_opt(config.get("vae_opt_path", DEFAULT_VAE_OPT), device)
        vae = load_vae(vae_opt)
        style_encoder = StyleMLP(config["style_encoder"])
        denoiser = HyperLoRADenoiser(film_lora_config(config["denoiser"]), opt, vae_opt.latent_dim)
        conditional = config.get("loss_conditional", {})
        conditioner = None
        if conditional.get("enabled", False):
            conditioner = TradeoffConditioner(int(config["style_encoder"]["style_dim"]), conditional)
        scheduler = DDIMScheduler(
            num_train_timesteps=opt.num_train_timesteps,
            beta_start=opt.beta_start,
            beta_end=opt.beta_end,
            beta_schedule=opt.beta_schedule,
            prediction_type=opt.prediction_type,
            clip_sample=False,
        )
        return cls(config, vae, style_encoder, denoiser, scheduler, conditioner).to(device)

    @property
    def device(self):
        return next(self.style_encoder.parameters()).device

    @property
    def conditional(self):
        return self.tradeoff_conditioner is not None

    def train(self, mode=True):
        # Baseline runs: the frozen VAE and denoiser follow ``mode`` like the adapters (their
        # dropout is active while training), as in the original Style-SALAD code.
        super().train(mode)
        if self.conditional:
            # Loss-conditional training uses the frozen networks as teachers: keep them deterministic.
            self.vae.eval()
            self.denoiser.eval()
        if self.style_teacher is not None:
            self.style_teacher.eval()
        return self

    def initialize_style_teacher(self):
        """Freeze a copy of the style encoder. Call only AFTER loading a trained checkpoint."""
        if not self.conditional:
            raise ValueError("The style teacher requires loss-conditional mode.")
        # With style=None the denoiser must be exactly the frozen SALAD content teacher.
        unexpected = [name for name, p in self.denoiser.named_parameters()
                      if p.requires_grad and "lora" not in name]
        if unexpected:
            raise ValueError(f"Content teacher contains trainable base weights: {unexpected[:4]}")
        self.style_teacher = deepcopy(self.style_encoder).requires_grad_(False).eval()

    # ------------------------------------------------------------------ encoding

    def encode_motion(self, motion, num_frames):
        """Motion [B, F, 263] -> (latent [B, T, 7, 32] zeroed on padding, len_mask [B, T]).

        The VAE encoder samples its latent, so this consumes the CUDA random generator.
        """
        len_mask = frames_to_mask(num_frames // 4).to(motion.device)
        with torch.no_grad():
            latent = self.vae.encode(motion)[0]
        len_mask = F.pad(len_mask, (0, latent.shape[1] - len_mask.shape[1]), mode="constant", value=False)
        return latent * len_mask[..., None, None].float(), len_mask

    def style_embedding(self, latent, len_mask):
        """Latent [B, T, 7, 32] -> unit style vector [B, S]."""
        return F.normalize(self.style_encoder(latent, len_mask), dim=1)

    def encode_style(self, motion, num_frames):
        """Motion [B, F, 263] -> unit style vector [B, S]."""
        return self.style_embedding(*self.encode_motion(motion, num_frames))

    def _recover_x0(self, x_t, v_pred, timesteps):
        """Clean latent from a v-prediction: x0 = sqrt(a_bar) * x_t - sqrt(1 - a_bar) * v."""
        alpha_bar = self.scheduler.alphas_cumprod.to(x_t.device)[timesteps].view(-1, 1, 1, 1)
        return alpha_bar.sqrt() * x_t - (1.0 - alpha_bar).sqrt() * v_pred

    # ------------------------------------------------------------------ training

    def forward(self, text, motion, num_frames, style_label, alpha=None):
        """One diffusion training step. ``alpha`` (conditional model only) defaults to a
        uniform sample in training mode and to ``eval_alpha`` in eval mode."""
        if alpha is not None and not self.conditional:
            raise ValueError("alpha requires model.loss_conditional.enabled: true.")
        if self.conditional and self.style_teacher is None:
            raise RuntimeError("Load a pretrained checkpoint and initialize_style_teacher() before forward().")
        # Caption dropout (numpy RNG). The conditional model validates with full captions.
        if self.training or not self.conditional:
            text = ["" if np.random.rand() < self.text_drop else t for t in text]
        latent, len_mask = self.encode_motion(motion, num_frames)
        style = self.style_embedding(latent, len_mask)

        # Each sample is generated with the style of its partner: 0<->1, 2<->3, ...
        if self.conditional and (style.size(0) % 2 or style.size(0) < 2):
            raise ValueError("Conditional training needs even, style-paired batches.")
        partner = torch.arange(style.size(0), device=style.device) ^ 1
        partner_style = style[partner]
        if self.conditional:
            if not torch.equal(style_label, style_label[partner]):
                raise ValueError("Adjacent samples must have the same style label (samples_per_style: 4).")
            alpha = self.tradeoff_conditioner.resolve(latent.shape[0], latent.device, value=alpha,
                                                      training=self.training)
            partner_style = self.tradeoff_conditioner(partner_style, alpha)

        valid = len_mask[..., None, None].float()
        timesteps = torch.randint(0, self.scheduler.config.num_train_timesteps, (latent.shape[0],),
                                  device=latent.device, dtype=torch.long)
        noise = torch.randn_like(latent) * valid
        noisy_latent = self.scheduler.add_noise(latent, noise, timesteps)
        word_emb, token_mask = self.denoiser.encode_text(text)
        pred = self.denoiser(noisy_latent, timesteps, word_emb, token_mask, len_mask, style=partner_style) * valid

        outputs = TrainingOutputs(pred, latent, noise, timesteps, style, style_label)
        if self.conditional:
            pred_x0 = self._recover_x0(noisy_latent, pred, timesteps) * valid
            outputs.tradeoff = self._tradeoff_terms(
                alpha, text, latent, len_mask, partner, noisy_latent, timesteps, word_emb, token_mask, pred_x0)
        return outputs

    def _tradeoff_terms(self, alpha, text, latent, len_mask, partner, noisy_latent, timesteps,
                        word_emb, token_mask, pred_x0):
        with torch.no_grad():
            target_style = F.normalize(self.style_teacher(latent[partner], len_mask[partner]).float(), dim=1)
            # style=None bypasses every HyperLoRA: the frozen SALAD denoiser is the content teacher.
            base_pred = self.denoiser(noisy_latent, timesteps, word_emb, token_mask, len_mask, style=None)
            content_target = self._recover_x0(noisy_latent, base_pred, timesteps)
        # Frozen teacher, but no no_grad here: gradients must reach the student through pred_x0.
        predicted_style = F.normalize(self.style_teacher(pred_x0, len_mask).float(), dim=1)
        return TradeoffTerms(
            alpha=alpha,
            style_error=1.0 - (predicted_style * target_style).sum(dim=1),
            content_error=masked_latent_mse(pred_x0, content_target, len_mask),
            content_valid=torch.tensor([bool(t.strip()) for t in text], device=latent.device),
        )

    # ------------------------------------------------------------------ sampling

    def generate(self, motion, text, lengths, style_lengths, num_inference_steps=50, alpha=None):
        """Generate one motion per caption in the style of the matching reference clip.

        motion [B, F_ref, 263] reference clips (training normalization), text [B] captions,
        lengths [B] output lengths, style_lengths [B] reference lengths.
        Returns [B, max(lengths), 263], zero after each length.
        """
        ctx = self.prepare_sampling(motion, text, lengths, style_lengths, num_inference_steps, alpha)
        z = torch.randn(ctx.z_shape, device=self.device, dtype=torch.float32) * self.scheduler.init_noise_sigma
        return self.sample(z, ctx)

    @torch.no_grad()
    def prepare_sampling(self, motion, text, lengths, style_lengths, num_inference_steps=50, alpha=None):
        device = self.device
        motion, lengths = motion.to(device), lengths.to(device)
        batch_size = motion.shape[0]
        scheduler = deepcopy(self.scheduler)
        scheduler.set_timesteps(int(num_inference_steps))
        reference, reference_mask = self.encode_motion(motion, style_lengths.to(device))
        style = self.style_embedding(reference, reference_mask)
        conditioned_style, alpha = self.condition_style(style, alpha)
        uncond_emb, uncond_mask = self.denoiser.encode_text([""] * batch_size)
        text_emb, text_mask = self.denoiser.encode_text(text)
        return SamplingContext(
            scheduler=scheduler,
            timesteps=scheduler.timesteps.to(device),
            len_mask=frames_to_mask(lengths // 4).to(device),
            motion_len_mask=frames_to_mask(lengths).to(device),
            style=style,
            conditioned_style=conditioned_style,
            alpha=alpha,
            word_emb=torch.cat([uncond_emb, text_emb, text_emb], dim=0),
            token_mask=torch.cat([uncond_mask, text_mask, text_mask], dim=0),
            z_shape=(batch_size, int(lengths.max()) // 4, *reference.shape[2:]),
        )

    def condition_style(self, style, alpha=None):
        """Apply the alpha conditioner (default ``inference_alpha``) -> (style, alpha or None)."""
        if not self.conditional:
            if alpha is not None:
                raise ValueError("alpha requires model.loss_conditional.enabled: true.")
            return style, None
        value = self.tradeoff_conditioner.inference_alpha if alpha is None else alpha
        alpha = self.tradeoff_conditioner.resolve(style.shape[0], style.device, value=value)
        return self.tradeoff_conditioner(style, alpha), alpha

    @torch.no_grad()
    def predict_v(self, z, timestep, ctx, text_weight=None, style_weight=None):
        """3-branch classifier-free guidance: one denoiser pass on [uncond; text; text + style]."""
        text_weight = self.text_weight if text_weight is None else float(text_weight)
        style_weight = self.style_weight if style_weight is None else float(style_weight)
        batch_size = z.shape[0]
        style_mask = torch.arange(3 * batch_size, device=z.device) >= 2 * batch_size
        v_all = self.denoiser(
            torch.cat([z, z, z], dim=0),
            timestep.expand(3 * batch_size),
            ctx.word_emb,
            ctx.token_mask,
            torch.cat([ctx.len_mask] * 3, dim=0),
            style=torch.cat([ctx.conditioned_style] * 3, dim=0),
            style_mask=style_mask,
        )
        v_uncond, v_text, v_style = v_all.chunk(3, dim=0)
        return v_uncond + text_weight * (v_text - v_uncond) + style_weight * (v_style - v_text)

    @torch.no_grad()
    def sample(self, z, ctx):
        """Reverse DDIM from noise ``z`` [B, T, 7, 32], then decode -> motion [B, F, 263]."""
        num_steps = len(ctx.timesteps)
        for step, timestep in enumerate(tqdm(ctx.timesteps, desc="Reverse diffusion")):
            v = self.predict_v(z, timestep, ctx)
            weight = self.style_guidance * self.style_guidance_schedule(step, num_steps)
            if weight > 0.0:
                z = z - weight * self.style_guidance_gradient(z, v, timestep, ctx)
                if self.recompute_v_guided:
                    v = self.predict_v(z, timestep, ctx)
            z = ctx.scheduler.step(v, timestep, z).prev_sample
        return self.vae.decode(z) * ctx.motion_len_mask[..., None].float()

    def style_guidance_loss(self, x0, len_mask, target_style):
        """Per-sample cosine distance [B] between the (unit) style of ``x0`` and the unit target."""
        style = F.normalize(self.style_encoder(x0, len_mask), dim=1)
        return 1.0 - (style * target_style).sum(dim=1)

    def style_guidance_gradient(self, z, v, timestep, ctx):
        """Raw gradient of the style loss w.r.t. z, per sample (the batch losses are summed, so
        each sample's gradient does not depend on the batch size). ``v`` is held constant."""
        batch_size = z.shape[0]
        with torch.enable_grad():
            z = z.detach().requires_grad_(True)
            valid = ctx.len_mask[..., None, None].float()
            x0 = self._recover_x0(z, v.detach(), timestep.expand(batch_size)) * valid
            loss = self.style_guidance_loss(x0, ctx.len_mask, ctx.style).sum()
            return torch.autograd.grad(loss, z)[0]


class GuidanceSchedule:
    """Multiplier in [0, 1] of the style-guidance weight at each sampling step.

    ``model.style_guidance_schedule`` keys (all optional):
      start_frac, end_frac  active window as fractions of the reverse process
                            (0 = first, noisiest step; 1 = last step); outside it the weight is 0
      schedule              shape inside the window: constant, linear_ramp, linear_decay,
                            cosine_ramp, cosine_decay or bell
    """

    SHAPES = {
        "constant": lambda u: 1.0,
        "linear_ramp": lambda u: u,
        "linear_decay": lambda u: 1.0 - u,
        "cosine_ramp": lambda u: 0.5 - 0.5 * math.cos(math.pi * u),
        "cosine_decay": lambda u: 0.5 + 0.5 * math.cos(math.pi * u),
        "bell": lambda u: math.sin(math.pi * u),
    }

    def __init__(self, start_frac=0.0, end_frac=1.0, schedule="constant"):
        self.start, self.end = float(start_frac), float(end_frac)
        if not 0.0 <= self.start <= self.end <= 1.0:
            raise ValueError(f"Need 0 <= start_frac <= end_frac <= 1, got {self.start}, {self.end}.")
        if schedule not in self.SHAPES:
            raise ValueError(f"Unknown guidance schedule '{schedule}'. Expected one of {sorted(self.SHAPES)}.")
        self.schedule = schedule

    @classmethod
    def from_config(cls, config):
        config = dict(config or {})
        unknown = set(config) - {"start_frac", "end_frac", "schedule"}
        if unknown:
            raise ValueError(f"Unknown style_guidance_schedule keys: {sorted(unknown)}.")
        return cls(**config)

    def __call__(self, step, num_steps):
        frac = 0.0 if num_steps <= 1 else step / (num_steps - 1)
        if frac < self.start or frac > self.end:
            return 0.0
        local = 1.0 if self.end == self.start else (frac - self.start) / (self.end - self.start)
        return float(self.SHAPES[self.schedule](local))


def film_lora_config(denoiser_config):
    """The HyperLoRA settings of ``model.denoiser`` (the only adapted layers are the FiLMs)."""
    layer = denoiser_config["transformer"]["layer"]
    if any(layer.get("attention", {}).values()):
        raise ValueError("LoRA inside attention layers is not supported; only the FiLM HyperLoRA is.")
    return layer["film"]["lora"]


def load_vae(vae_opt):
    print(f"Loading SALAD VAE {vae_opt.name}")
    vae = VAE(vae_opt)
    path = os.path.join(vae_opt.checkpoints_dir, vae_opt.dataset_name, vae_opt.name, "model", "net_best_fid.tar")
    vae.load_state_dict(torch.load(path, map_location="cpu")["vae"])
    vae.freeze()
    return vae
