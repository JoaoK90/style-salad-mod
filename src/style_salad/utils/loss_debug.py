"""Bounded inspection of Style-SALAD forward inputs and loss calls.

Copy this file to src/style_salad/utils/loss_debug.py.
In train.py, import print_forward_once and print_loss_once from
style_salad.utils.loss_debug.

Inside the TRAINING batch loop (after calibration):
    out = model(captions, motions, num_frames, style_idxs)
    print_forward_once(captions, motions, num_frames, style_idxs, out)

Inside that loop's loss calculation:
    raw = fn(spec, model, out)
    print_loss_once(name, spec, model, out, raw)

Remove the old per-batch debug prints, or guard them with:
    if epoch == 1 and batch_idx == 0:

Only one forward and one call per loss name are printed in each phase.
These are numerical summaries; they do not create latent plots.
"""

import torch


_printed_forward = set()
_printed_losses = set()


def _summary(value):
    # Inspect a detached sample without changing the training tensor. #
    if torch.is_tensor(value):
        sample = value.detach().reshape(-1)[:6].cpu().tolist()
        return (
            f"shape={tuple(value.shape)}, dtype={value.dtype}, "
            f"device={value.device}, requires_grad={value.requires_grad}, "
            f"first6={sample}"
        )
    if isinstance(value, torch.nn.Module):
        return f"{type(value).__name__}(training={value.training})"
    if isinstance(value, dict):
        entries = list(value.items())[:12]
        body = ", ".join(f"{key!r}: {_summary(item)}" for key, item in entries)
        suffix = ", ..." if len(value) > 12 else ""
        return "{" + body + suffix + "}"
    if isinstance(value, (list, tuple)):
        first = [repr(item)[:160] for item in value[:2]]
        return f"len={len(value)}, first2={first}"
    return repr(value)[:160]


def print_forward_once(text, motion, num_frames, style_label, out, phase="train"):
    # Print only the first forward inspected in this phase. #
    if phase in _printed_forward:
        return
    _printed_forward.add(phase)
    print(f"\n[DEBUG {phase}] forward inputs", flush=True)
    for name, value in (
        ("text", text), ("motion", motion),
        ("num_frames", num_frames), ("style_label", style_label),
    ):
        print(f"  {name}: {_summary(value)}", flush=True)
    print(f"  latent / z0 after VAE and masking: {_summary(out['latent'])}", flush=True)


def print_loss_once(name, spec, model, out, raw, phase="train"):
    # Print each registered loss once, including every forward-output key. #
    key = (phase, name)
    if key in _printed_losses:
        return
    _printed_losses.add(key)
    print(f"\n[DEBUG {phase}] loss={name}: fn(spec, model, out)", flush=True)
    print(f"  input spec: {_summary(spec)}", flush=True)
    print(f"  input model: {_summary(model)}", flush=True)
    for field, value in out.items():
        print(f"  input out[{field!r}]: {_summary(value)}", flush=True)
    print(f"  output raw: {_summary(raw)}", flush=True)
