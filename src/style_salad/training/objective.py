"""The training objective: the configured loss terms, their RMS normalization and weights.

    total = sum over terms of  weight * raw / scale

Each ``scale`` is the RMS of the raw term over ``steps`` calibration batches (at least
``tau``), measured once before training and then frozen. Terms with ``normalize: false``
use scale 1.

Loss terms (keys of the ``loss`` section in the YAML files):
    style                velocity MSE of the style-modulated denoiser
    supcon               supervised contrastive loss on the style embeddings
    conditional_style    alpha-weighted style objective (loss-conditional model)
    conditional_content  (1 - alpha)-weighted content objective (loss-conditional model)
    style_stats          pose statistics of the decoded prediction vs the partner clip
                         (needs model.style_stats_loss)
    humanml              velocity MSE on the HumanML3D half-batch (S1 mixed training: self-
                         reconstruction + null-style prior preservation; needs a ``humanml`` section)
"""
from collections import defaultdict

import torch
import torch.nn.functional as F
from tqdm import tqdm

LOSS_TERMS = ("style", "supcon", "conditional_style", "conditional_content", "style_stats", "humanml")


def velocity_loss(model, outputs):
    target = model.scheduler.get_velocity(outputs.latent, outputs.noise, outputs.timesteps).detach()
    return F.mse_loss(outputs.pred, target)


def supcon_loss(style, labels, temperature):
    """Clips of the same style attract each other, clips of other styles repel."""
    style = F.normalize(style, dim=1)  # the model already normalizes; kept for identical numerics
    sim = torch.matmul(style, style.T) / temperature
    not_self = ~torch.eye(sim.size(0), dtype=torch.bool, device=style.device)
    sim = sim - sim.max(dim=1, keepdim=True).values
    labels = labels.view(1, -1)
    positives = (labels == labels.T) & not_self
    denominator = (torch.exp(sim) * not_self).sum(dim=1, keepdim=True) + 1e-8
    log_prob = sim - torch.log(denominator)
    mean_log_prob_pos = (positives.float() * log_prob).sum(dim=1) / (positives.sum(dim=1) + 1e-8)
    return -mean_log_prob_pos.mean()


def tradeoff_loss(terms, style_objective, calibrating):
    """Mean of the per-sample style (or content) errors, weighted by alpha (or 1 - alpha).

    Calibration measures the UNWEIGHTED errors. Content errors of samples whose caption
    was dropped are ignored.
    """
    errors = (terms.style_error if style_objective else terms.content_error).float()
    valid = torch.ones_like(errors) if style_objective else terms.content_valid.float()
    coefficient = 1.0
    if not calibrating:
        coefficient = terms.alpha if style_objective else 1.0 - terms.alpha
    return (errors * valid * coefficient).sum() / valid.sum().clamp_min(1.0)


class Objective:
    def __init__(self, loss_config, tau):
        unknown = set(loss_config) - set(LOSS_TERMS)
        if unknown:
            raise ValueError(f"Unknown loss terms {sorted(unknown)}; expected some of {LOSS_TERMS}.")
        self.config = loss_config
        self.tau = float(tau)
        self.scales = None
        self.humanml_batches = None  # endless iterator of HumanML3D batches (S1), set by train.py

    def raw_terms(self, model, outputs, calibrating=False):
        """{term name: raw loss}, in config order."""
        raw = {}
        for name, spec in self.config.items():
            if name == "style":
                raw[name] = velocity_loss(model, outputs)
            elif name == "supcon":
                raw[name] = supcon_loss(outputs.style, outputs.style_label, spec["temperature"])
            elif name == "humanml":
                if outputs.humanml is None:  # validation runs on 100STYLE only
                    continue
                raw[name] = velocity_loss(model, outputs.humanml)
            elif name == "style_stats":
                if outputs.style_stats is None:
                    raise ValueError("loss.style_stats needs model.style_stats_loss.")
                raw[name] = outputs.style_stats
            else:
                raw[name] = tradeoff_loss(outputs.tradeoff, name == "conditional_style", calibrating)
        return raw

    def __call__(self, model, outputs):
        """-> (total loss, {term name: (scaled, normalized, raw)})."""
        total = torch.zeros((), device=outputs.pred.device)
        values = {}
        for name, raw in self.raw_terms(model, outputs).items():
            norm = raw / self.scales[name]
            scaled = self.config[name]["weight"] * norm
            values[name] = (scaled, norm, raw)
            total += scaled
        return total, values

    def extra_inputs(self):
        """Keyword arguments of the training forward pass (the HumanML3D batch for S1)."""
        return {} if self.humanml_batches is None else {"humanml": next(self.humanml_batches)}

    @torch.no_grad()
    def calibrate(self, model, loader, steps, device, autocast):
        """Measure the RMS scales on ``steps`` batches with the model in eval mode."""
        sum_sq = defaultdict(float)
        n = 0
        progress = tqdm(loader, total=steps)
        # Note: one batch more than ``steps`` is drawn before the loop stops (its random crops
        # are part of the training random stream, so this is kept for reproducibility).
        for i, (captions, motions, num_frames, style_idxs) in enumerate(progress):
            if i >= steps:
                break
            with autocast():
                outputs = model(captions, motions.to(device), num_frames.to(device), style_idxs.to(device),
                                **self.extra_inputs())
                raw = self.raw_terms(model, outputs, calibrating=True)
                total = torch.zeros((), device=device)
                for name, value in raw.items():
                    total += self.config[name]["weight"] * value
            for name, value in raw.items():
                if self.config[name].get("normalize", True):
                    value = value.detach().float().item()
                    sum_sq[name] += value * value
            n += 1
            progress.set_postfix(loss=float(total.item()))

        self.scales = {}
        for name, spec in self.config.items():
            if spec.get("normalize", True):
                self.scales[name] = max((sum_sq[name] / max(1, n)) ** 0.5, self.tau)
            else:
                self.scales[name] = 1.0
        print("Frozen RMS denominators:", {k: round(v, 6) for k, v in self.scales.items()})
        return self.scales
