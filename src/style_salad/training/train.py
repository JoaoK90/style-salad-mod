"""Train the Style-SALAD adapters (style encoder + HyperLoRA heads) on 100STYLE.

    python -m style_salad.training.train --config configs/exp2_baseline.yaml

Before training, the RMS of every loss term is measured on ``steps`` batches and frozen (see
``objective.py``). Then, after each epoch:

* held-out validation losses (``validation.enabled``),
* ``<checkpoint_dir>/latest.ckpt`` and, every ``save_every`` epochs, ``epoch_XXXX.ckpt``,
* a 3D t-SNE of the style embeddings every ``tsne_every`` epochs,
* the SRA/FID of generated clips (``epoch_eval.enabled``).

TensorBoard logs go to ``./artifacts/tensorboard/<run_name>``.
"""
import os

# Cap host-side threads so concurrent jobs do not oversubscribe the CPU; values already set in
# the shell win. This must run before numpy/torch are imported to reach every BLAS library.
for _name, _threads in (("OMP_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"), ("OPENBLAS_NUM_THREADS", "4"),
                        ("NUMEXPR_NUM_THREADS", "4"), ("TORCH_NUM_INTEROP_THREADS", "1")):
    os.environ.setdefault(_name, _threads)

import argparse  # noqa: E402
from collections import defaultdict  # noqa: E402
from functools import partial  # noqa: E402

import torch  # noqa: E402
from torch.utils.tensorboard import SummaryWriter  # noqa: E402
from tqdm import tqdm  # noqa: E402

from style_salad.config import load_config  # noqa: E402
from style_salad.data.style100 import Dataset100STYLE  # noqa: E402
from style_salad.models.checkpoints import trainable_state_dict  # noqa: E402
from style_salad.models.t2sm import Text2StylizedMotion  # noqa: E402
from style_salad.training.conditional import (  # noqa: E402
    initialize_conditional_training, save_conditional_metadata,
)
from style_salad.training.epoch_eval import prepare_epoch_evaluator  # noqa: E402
from style_salad.training.objective import Objective  # noqa: E402
from style_salad.training.tsne import plot_tsne  # noqa: E402
from style_salad.training.validation import REDUCTIONS, run_validation_epoch, training_loaders  # noqa: E402
from style_salad.utils.random_state import set_seed  # noqa: E402


def train_epoch(model, objective, optimizer, loader, device, autocast, epoch, writer):
    """One pass over ``loader`` -> {"Total" and each term: mean (scaled, norm, raw)}."""
    sums = defaultdict(lambda: [0.0, 0.0, 0.0])
    num_batches = 0
    progress = tqdm(loader, total=len(loader), desc=f"[Train] Epoch {epoch}")
    for batch_idx, (captions, motions, num_frames, style_idxs) in enumerate(progress):
        optimizer.zero_grad(set_to_none=True)
        with autocast():
            outputs = model(captions, motions.to(device), num_frames.to(device), style_idxs.to(device),
                            **objective.extra_inputs())
            if outputs.tradeoff is not None:
                writer.add_scalar("Train/Alpha/mean", outputs.tradeoff.alpha.mean().item(),
                                  (epoch - 1) * len(loader) + batch_idx)
            total, values = objective(model, outputs)
        total.backward()
        optimizer.step()
        progress.set_postfix(loss=float(total.item()))
        for name, triple in values.items():
            for i, value in enumerate(triple):
                sums[name][i] += value.item()
        num_batches += 1

    num_batches = max(num_batches, 1)
    means = {name: tuple(value / num_batches for value in sums[name]) for name in objective.config}
    totals = tuple(sum(sums[name][i] for name in objective.config) / num_batches for i in range(3))
    return {"Total": totals, **means}


def log_training_losses(writer, epoch, means):
    for name, values in means.items():
        for reduction, value in zip(REDUCTIONS, values):
            writer.add_scalar(f"Train/{reduction}/{name}", value, epoch)
    scaled, norm, raw = means["Total"]
    print(f"Epoch {epoch} | Train scaled: {scaled:.4f} | Train norm: {norm:.4f} | Train raw: {raw:.4f}")


def save_checkpoints(model, config, epoch):
    state = trainable_state_dict(model)
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    torch.save(state, os.path.join(config["checkpoint_dir"], "latest.ckpt"))
    save_every = config.get("save_every", 10)
    if save_every and epoch % save_every == 0:
        torch.save(state, os.path.join(config["checkpoint_dir"], f"epoch_{epoch:04d}.ckpt"))


def main():
    parser = argparse.ArgumentParser(description="Train Style-SALAD.")
    parser.add_argument("--config", required=True, help="Experiment YAML file")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Style-SALAD training requires a CUDA-capable GPU.")
    device = torch.device("cuda")
    use_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    autocast = partial(torch.autocast, "cuda", dtype=torch.bfloat16, enabled=use_bf16)
    print(f"use_bf16: {use_bf16}")

    config = load_config(args.config)
    set_seed(config["random_seed"])
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    torch.set_num_interop_threads(int(os.environ["TORCH_NUM_INTEROP_THREADS"]))
    os.makedirs(config["result_dir"], exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join("./artifacts/tensorboard", config["run_name"]))

    # Construction order matters: each step consumes random numbers of the training stream.
    dataset = Dataset100STYLE(config["dataset"])
    train_set, train_loader, validation = training_loaders(config, dataset)
    model = Text2StylizedMotion.from_config(config["model"], device)
    initialize_conditional_training(model, config)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=config["lr"])
    objective = Objective(config["loss"], config["tau"])
    if config.get("humanml"):
        from style_salad.data.humanml import humanml_batches
        objective.humanml_batches = humanml_batches(config["humanml"], device)

    model.eval()
    scales = objective.calibrate(model, train_loader, config["steps"], device, autocast)
    save_conditional_metadata(model, config, scales)
    model.train()

    tsne_every = int(config.get("tsne_every", 10))
    epoch_evaluator = prepare_epoch_evaluator(config, validation, device)
    try:
        for epoch in range(1, config["epochs"] + 1):
            train_means = train_epoch(model, objective, optimizer, train_loader, device, autocast, epoch, writer)
            log_training_losses(writer, epoch, train_means)
            if validation is not None:
                run_validation_epoch(model, objective, validation, device, epoch, writer, autocast, train_means)
            save_checkpoints(model, config, epoch)
            if tsne_every > 0 and epoch % tsne_every == 0:
                plot_tsne(model, train_set, int(config["sampler"]["batch_size"]), epoch, config["result_dir"],
                          dataset.style_names, int(config.get("tsne_max_samples", 1000)), writer)
            if epoch_evaluator is not None and (epoch % epoch_evaluator.every == 0 or epoch == config["epochs"]):
                epoch_evaluator.run_epoch(model, epoch, writer)
    finally:
        try:
            if epoch_evaluator is not None:
                epoch_evaluator.save_curves(writer)
        finally:
            writer.close()


if __name__ == "__main__":
    main()
