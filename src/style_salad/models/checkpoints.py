"""Style-SALAD checkpoints: only the trainable (adapter) weights are saved.

The frozen SALAD VAE/denoiser/CLIP weights always come from their own checkpoints, so a
Style-SALAD ``.ckpt`` holds the style encoder, the HyperLoRA heads and, for loss-conditional
runs, the trade-off conditioner.
"""
import os

import torch

CONDITIONER_PREFIX = "tradeoff_conditioner."


def trainable_state_dict(model):
    """The trainable entries of ``model.state_dict()``, in state-dict order."""
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    return {name: value for name, value in model.state_dict().items() if name in trainable}


def load_adaptation_state(model, state, allow_new_conditioner=False):
    """Load adapter weights, refusing checkpoints that would silently drop a learned part.

    ``allow_new_conditioner`` lets a baseline checkpoint initialize a NEW loss-conditional
    run; generating with a conditional model always needs its saved conditioner.
    """
    conditional = getattr(model, "tradeoff_conditioner", None) is not None
    if not conditional and any(key.startswith(CONDITIONER_PREFIX) for key in state):
        raise ValueError("This checkpoint needs model.loss_conditional.enabled: true.")
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    missing = expected - state.keys()
    if allow_new_conditioner:
        missing = {key for key in missing if not key.startswith(CONDITIONER_PREFIX)}
    if missing:
        names = ", ".join(sorted(missing)[:6])
        raise ValueError(f"Incomplete adaptation checkpoint; missing parameters: {names}")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"Unexpected checkpoint keys: {result.unexpected_keys[:8]}")
    return result


def load_checkpoint(model, path, allow_new_conditioner=False):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing Style-SALAD checkpoint: {path}")
    state = torch.load(path, map_location=model.device, weights_only=True)
    return load_adaptation_state(model, state, allow_new_conditioner)
