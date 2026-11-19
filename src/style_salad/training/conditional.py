"""Warm-start an opt-in loss-conditional experiment."""

import torch
import json
from pathlib import Path

from style_salad.models.tradeoff import load_adaptation_state


def initialize_conditional_training(model, config):
    if model.tradeoff_conditioner is None:
        if any(name.startswith("conditional_") for name in config["loss"]):
            raise ValueError("Conditional losses need model.loss_conditional.enabled: true.")
        return
    required = {"style", "conditional_style", "conditional_content"}
    if not required.issubset(config["loss"]):
        raise ValueError(f"Conditional training requires losses {sorted(required)}.")
    if any(float(config["loss"][name]["weight"]) <= 0 for name in required):
        raise ValueError("Velocity and both conditional losses need positive weights.")
    if any(not config["loss"][name].get("normalize", True)
           for name in ("conditional_style", "conditional_content")):
        raise ValueError("Use RMS normalization for both conditional objectives.")
    if int(config.get("steps", 0)) < 1:
        raise ValueError("Conditional training needs at least one RMS calibration batch.")
    if model.scheduler.config.prediction_type != "v_prediction":
        raise ValueError("This experiment requires the pretrained v_prediction denoiser.")
    checkpoint = config.get("init_checkpoint")
    if not checkpoint:
        raise ValueError("Set init_checkpoint to an already trained Style-SALAD checkpoint.")
    state = torch.load(checkpoint, map_location=model.device, weights_only=True)
    # Continuing this experiment would also require the original teacher and RMS
    # scales. Refuse to silently reset either using a new conditional checkpoint.
    if any(name.startswith("tradeoff_conditioner.") for name in state):
        raise ValueError("init_checkpoint must be the baseline checkpoint; exact resume is not implemented.")
    load_adaptation_state(model, state, allow_new_conditioner=True)
    model.initialize_style_teacher()
    model.train(model.training)
    print(f"Loss-conditional warm start: {checkpoint}; alpha in "
          f"[{model.tradeoff_conditioner.low}, {model.tradeoff_conditioner.high}]")


def save_conditional_metadata(model, config, scales):
    if model.tradeoff_conditioner is None:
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
