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
from style_salad.models.transformer import StyleTokens, repeat_style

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
    style_stats: Optional[torch.Tensor] = None  # scalar style-statistics loss (model.style_stats_loss)
    humanml: Optional["TrainingOutputs"] = None  # S1 mixed training: the HumanML3D half-batch


@dataclass
class SamplingContext:
    """Everything that stays fixed during the reverse diffusion of one batch."""
    scheduler: DDIMScheduler         # private copy set to this run's steps: sampling never changes the model
    timesteps: torch.Tensor          # DDIM timesteps, from noisy to clean
    len_mask: torch.Tensor           # [B, T] valid latent frames of the output
    motion_len_mask: torch.Tensor    # [B, F] valid frames of the output
    style: torch.Tensor              # [B, S] unit reference style: the target of style guidance
    conditioned_style: object        # [B, S] style fed to the HyperLoRAs (after the alpha conditioner),
                                     # or StyleTokens for the style cross-attention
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
        self.style_vae = None  # trainable copy of the VAE encoder for the style path, see from_config
        self.style_drop = float(config.get("style_drop", 0.0))  # used by style-attention models only
        self.style_stats_config = config.get("style_stats_loss") or None
        # S4: instance normalization over time of what the style encoder reads ("StyleRemover")
        self.style_instance_norm = bool(config["style_encoder"].get("instance_norm", False))

    @classmethod
    def from_config(cls, config, device=None):
        """Load SALAD and build the adapters. Construction order fixes the random initial weights."""
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        opt = get_opt(config.get("denoiser_opt_path", DEFAULT_DENOISER_OPT), device)
        vae_opt = get_opt(config.get("vae_opt_path", DEFAULT_VAE_OPT), device)
        vae = load_vae(vae_opt)
        style_encoder = StyleMLP(config["style_encoder"])
        denoiser = HyperLoRADenoiser(film_lora_config(config["denoiser"]), opt, vae_opt.latent_dim,
                                     style_attention_config(config), style_gates_config(config))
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
        model = cls(config, vae, style_encoder, denoiser, scheduler, conditioner)
        if config["style_encoder"].get("train_vae_encoder", False):
            model.style_vae = make_style_vae(vae)
        return model.to(device)

    @property
    def device(self):
        return next(self.style_encoder.parameters()).device

    @property
    def uses_style_tokens(self):
        return getattr(self.denoiser, "style_token_proj", None) is not None

    @property
    def needs_style_vector(self):
        """Token models that also feed the style vector (hybrid HyperLoRA and/or style gates)."""
        return bool(getattr(self.denoiser, "hybrid", False) or getattr(self.denoiser, "uses_gates", False))

    def token_condition(self, tokens, len_mask, vector):
        return self.denoiser.style_tokens(tokens, len_mask, vector=vector if self.needs_style_vector else None)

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

    def style_input(self, motion, latent, len_mask):
        """What the style encoder reads: the frozen VAE latent, or the latent mean of the
        trainable style VAE encoder (``style_encoder.train_vae_encoder``)."""
        if self.style_vae is not None:
            latent = self.style_vae.encode_mean(motion) * len_mask[..., None, None].to(latent.dtype)
        return self._remove_content(latent, len_mask)

    def _remove_content(self, latent, len_mask):
        if not self.style_instance_norm:
            return latent
        return instance_norm_time(latent, len_mask)

    def style_of_latent(self, latent, len_mask):
        """Raw style [B, S] of a diffusion latent (decoded and re-encoded for the style VAE)."""
        if self.style_vae is not None:
            latent = self.style_vae.encode_mean(self.vae.decode(latent)) * len_mask[..., None, None].to(latent.dtype)
        return self.style_encoder(self._remove_content(latent, len_mask), len_mask)

    def encode_style(self, motion, num_frames):
        """Motion [B, F, 263] -> unit style vector [B, S]."""
        latent, len_mask = self.encode_motion(motion, num_frames)
        return self.style_embedding(self.style_input(motion, latent, len_mask), len_mask)

    def reference_condition(self, motion, num_frames):
        """Reference clips -> (unit style [B, S], denoiser condition: style vector or StyleTokens,
        latent shape (7, 32))."""
        latent, len_mask = self.encode_motion(motion, num_frames)
        tokens = self.style_encoder.tokens(self.style_input(motion, latent, len_mask), len_mask)
        style = F.normalize(self.style_encoder.pool(tokens, len_mask), dim=1)
        if self.uses_style_tokens:
            return style, self.token_condition(tokens, len_mask, style), latent.shape[2:]
        return style, style, latent.shape[2:]

    def _recover_x0(self, x_t, v_pred, timesteps):
        """Clean latent from a v-prediction: x0 = sqrt(a_bar) * x_t - sqrt(1 - a_bar) * v."""
        alpha_bar = self.scheduler.alphas_cumprod.to(x_t.device)[timesteps].view(-1, 1, 1, 1)
        return alpha_bar.sqrt() * x_t - (1.0 - alpha_bar).sqrt() * v_pred

    # ------------------------------------------------------------------ training

    def forward(self, text, motion, num_frames, style_label, alpha=None, humanml=None):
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
        tokens = self.style_encoder.tokens(self.style_input(motion, latent, len_mask), len_mask)
        style = F.normalize(self.style_encoder.pool(tokens, len_mask), dim=1)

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
        condition, style_mask = partner_style, None
        if self.uses_style_tokens:
            condition = self.token_condition(tokens[partner], len_mask[partner], partner_style)
            if self.training and self.style_drop > 0:
                style_mask = torch.rand(latent.shape[0], device=latent.device) >= self.style_drop
        pred = self.denoiser(noisy_latent, timesteps, word_emb, token_mask, len_mask, style=condition,
                             style_mask=style_mask) * valid

        outputs = TrainingOutputs(pred, latent, noise, timesteps, style, style_label)
        if humanml is not None:
            outputs.humanml = self._humanml_outputs(*humanml)
        if self.style_stats_config:
            outputs.style_stats = self._style_stats_loss(noisy_latent, pred, timesteps, valid, motion,
                                                         num_frames, partner)
        if self.conditional:
            pred_x0 = self._recover_x0(noisy_latent, pred, timesteps) * valid
            outputs.tradeoff = self._tradeoff_terms(
                alpha, text, latent, len_mask, partner, noisy_latent, timesteps, word_emb, token_mask, pred_x0)
        return outputs

    def _humanml_outputs(self, text, motion, num_frames, ref_motion, ref_frames, null):
        """S1 mixed training on HumanML3D (real captions). Rows with ``null`` [B] (bool) get the null
        style (zero style vector / zero style tokens: prior preservation, the adapters must stay
        ~identity); the others take the style of another crop of the same clip (self-reconstruction).
        Returns TrainingOutputs (style = unit style of the reference crops)."""
        if self.training:
            text = ["" if np.random.rand() < self.text_drop else t for t in text]
        latent, len_mask = self.encode_motion(motion, num_frames)
        ref_latent, ref_mask = self.encode_motion(ref_motion, ref_frames)
        tokens = self.style_encoder.tokens(self.style_input(ref_motion, ref_latent, ref_mask), ref_mask)
        style = F.normalize(self.style_encoder.pool(tokens, ref_mask), dim=1)
        keep = (~null).to(style.dtype)
        vector = style * keep[:, None]
        condition = vector
        if self.uses_style_tokens:
            condition = self.token_condition(tokens * keep[:, None, None, None], ref_mask, vector)
        valid = len_mask[..., None, None].float()
        timesteps = torch.randint(0, self.scheduler.config.num_train_timesteps, (latent.shape[0],),
                                  device=latent.device, dtype=torch.long)
        noise = torch.randn_like(latent) * valid
        noisy_latent = self.scheduler.add_noise(latent, noise, timesteps)
        word_emb, token_mask = self.denoiser.encode_text(text)
        pred = self.denoiser(noisy_latent, timesteps, word_emb, token_mask, len_mask, style=condition) * valid
        return TrainingOutputs(pred, latent, noise, timesteps, style, torch.full_like(num_frames, -1))

    def _style_stats_loss(self, noisy_latent, pred, timesteps, valid, motion, num_frames, partner):
        """Content-independent pose statistics of the decoded prediction vs the partner clip.

        On low-noise samples (timestep < ``max_timestep``): decode x0_hat, then compare the
        per-dimension mean, standard deviation and covariance over valid frames of the local
        joint positions and velocities with those of the real partner clip (same style).
        """
        use = timesteps < int(self.style_stats_config.get("max_timestep", 400))
        if not bool(use.any()):
            return pred.sum() * 0.0
        x0 = self._recover_x0(noisy_latent[use], pred[use], timesteps[use]) * valid[use]
        decoded = self.vae.decode(x0).float()
        target = motion[partner][use].float()
        frames = min(decoded.shape[1], target.shape[1])
        dims = torch.cat([torch.arange(4, 67), torch.arange(193, 259)]).to(decoded.device)
        own = motion_statistics(decoded[:, :frames, dims], num_frames[use])
        ref = motion_statistics(target[:, :frames, dims], num_frames[partner][use])
        components = self.style_stats_config.get("components", ["mean", "std", "cov"])
        return sum(F.mse_loss(a, b) for name, a, b in zip(("mean", "std", "cov"), own, ref) if name in components)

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
        style, condition, latent_shape = self.reference_condition(motion, style_lengths.to(device))
        conditioned_style, alpha = self.condition_style(style, alpha)
        if self.uses_style_tokens:
            conditioned_style = condition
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
            z_shape=(batch_size, int(lengths.max()) // 4, *latent_shape),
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
            style=repeat_style(ctx.conditioned_style, 3),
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
        style = F.normalize(self.style_of_latent(x0, len_mask), dim=1)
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
    """The HyperLoRA settings of ``model.denoiser`` (None: no HyperLoRA, ``film.lora: null``)."""
    layer = denoiser_config["transformer"]["layer"]
    if any(layer.get("attention", {}).values()):
        raise ValueError("LoRA inside attention layers is not supported; only the FiLM HyperLoRA is.")
    return layer["film"].get("lora")


def style_attention_config(config):
    """``model.denoiser.style_attention`` ({enabled, scale}) or None."""
    options = config["denoiser"].get("style_attention") or {}
    if not options.get("enabled", False):
        return None
    return {**options, "style_dim": int(config["style_encoder"]["style_dim"])}


def style_gates_config(config):
    """``model.denoiser.style_gates`` ({enabled, hidden_dim, depth_scaling}) or None (S3)."""
    options = config["denoiser"].get("style_gates") or {}
    if not options.get("enabled", False):
        return None
    return {**options, "style_dim": int(config["style_encoder"]["style_dim"])}


def instance_norm_time(latent, len_mask, eps=1e-5):
    """Masked instance normalization over time of latent [B, T, 7, C] (per body part and channel)."""
    valid = len_mask[:, :, None, None].to(latent.dtype)
    count = valid.sum(1, keepdim=True).clamp(min=1.0)
    mean = (latent * valid).sum(1, keepdim=True) / count
    var = (((latent - mean) ** 2) * valid).sum(1, keepdim=True) / count
    return (latent - mean) / (var + eps).sqrt() * valid


def motion_statistics(features, lengths):
    """features [B, F, C], lengths [B] -> (mean [B, C], std [B, C], covariance [B, C, C]) over valid frames."""
    mask = (torch.arange(features.shape[1], device=features.device)[None] < lengths[:, None]).float()[..., None]
    count = mask.sum(dim=1).clamp_min(1.0)
    mean = (features * mask).sum(dim=1) / count
    centered = (features - mean[:, None]) * mask
    std = ((centered ** 2).sum(dim=1) / count + 1e-6).sqrt()
    covariance = torch.einsum("bfc,bfd->bcd", centered, centered) / count[..., None]
    return mean, std, covariance


class StyleVAEEncoder(nn.Module):
    """Trainable copy of the SALAD VAE encoder used only to read the style of a motion."""

    def __init__(self, vae):
        super().__init__()
        self.motion_enc = deepcopy(vae.motion_enc)
        self.conv_enc = deepcopy(vae.conv_enc)
        self.dist = deepcopy(vae.dist)
        self.requires_grad_(True)

    def encode_mean(self, motion):
        """Motion [B, F, 263] -> latent mean [B, F/4, 7, 32]."""
        x = self.conv_enc(self.motion_enc(motion.float()))
        return self.dist(x).chunk(2, dim=-1)[0]


def make_style_vae(vae):
    return StyleVAEEncoder(vae)


def load_vae(vae_opt):
    print(f"Loading SALAD VAE {vae_opt.name}")
    vae = VAE(vae_opt)
    path = os.path.join(vae_opt.checkpoints_dir, vae_opt.dataset_name, vae_opt.name, "model", "net_best_fid.tar")
    vae.load_state_dict(torch.load(path, map_location="cpu")["vae"])
    vae.freeze()
    return vae
