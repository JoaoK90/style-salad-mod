"""Setup of the opt-in loss-conditional (alpha) experiment: config checks and warm start.

A loss-conditional run starts from a trained baseline checkpoint: the baseline adapters are
loaded, the trade-off conditioner starts at zero, and a frozen copy of the baseline style
encoder becomes the style teacher.
"""
import json
from pathlib import Path

import torch

from style_salad.models.checkpoints import CONDITIONER_PREFIX, load_adaptation_state

REQUIRED_LOSSES = ("style", "conditional_style", "conditional_content")


def initialize_conditional_training(model, config):
    """Validate the config and warm-start ``model`` (no-op for baseline runs)."""
    losses = config["loss"]
    if not model.conditional:
        if any(name.startswith("conditional_") for name in losses):
            raise ValueError("Conditional losses need model.loss_conditional.enabled: true.")
        return
    if not set(REQUIRED_LOSSES) <= set(losses):
        raise ValueError(f"Conditional training requires losses {sorted(REQUIRED_LOSSES)}.")
    if any(float(losses[name]["weight"]) <= 0 for name in REQUIRED_LOSSES):
        raise ValueError("Velocity and both conditional losses need positive weights.")
    if not all(losses[name].get("normalize", True) for name in ("conditional_style", "conditional_content")):
        raise ValueError("Use RMS normalization for both conditional objectives.")
    if int(config.get("steps", 0)) < 1:
        raise ValueError("Conditional training needs at least one RMS calibration batch.")
    if model.scheduler.config.prediction_type != "v_prediction":
        raise ValueError("This experiment requires the pretrained v_prediction denoiser.")
    checkpoint = config.get("init_checkpoint")
    if not checkpoint:
        raise ValueError("Set init_checkpoint to an already trained Style-SALAD checkpoint.")

    state = torch.load(checkpoint, map_location=model.device, weights_only=True)
    # Resuming would also need the original teacher and RMS scales: refuse instead of resetting them.
    if any(name.startswith(CONDITIONER_PREFIX) for name in state):
        raise ValueError("init_checkpoint must be the baseline checkpoint; exact resume is not implemented.")
    load_adaptation_state(model, state, allow_new_conditioner=True)
    model.initialize_style_teacher()
    conditioner = model.tradeoff_conditioner
    print(f"Loss-conditional warm start: {checkpoint}; alpha in [{conditioner.low}, {conditioner.high}]")


def save_conditional_metadata(model, config, scales):
    """Write ``<result_dir>/loss_conditional.json`` (conditional runs only)."""
    if not model.conditional:
        return
    path = Path(config["result_dir"]) / "loss_conditional.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "init_checkpoint": str(config["init_checkpoint"]),
        "loss_conditional": config["model"]["loss_conditional"],
        "loss": config["loss"],
        "rms_scales": scales,
        "content_objective": "text_only_base_denoiser_x0_distillation",
        "style_objective": "frozen_baseline_style_encoder_cosine",
    }, indent=2) + "\n", encoding="utf-8")
