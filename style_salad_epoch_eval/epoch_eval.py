"""Generated-motion SRA/FID monitoring on a fixed held-out 100STYLE subset."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def classifier_labels(path, nclasses):
    """Use the classifier's motion-ID labels, never training style indices."""
    labels = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 3:
            label = int(parts[2])
            if not 0 <= label < nclasses:
                raise ValueError(f"Classifier label outside [0, {nclasses}): {line}")
            motion_id = Path(parts[0]).stem
            if motion_id in labels and labels[motion_id] != label:
                raise ValueError(f"Conflicting classifier labels for {motion_id}")
            labels[motion_id] = label
    return labels


def select_samples(items, labels, max_samples, seed):
    """Fixed unique item indices, round-robin over the classifier classes."""
    pools, excluded = defaultdict(list), []
    for index, item in enumerate(items):
        motion_id = str(item["motion_id"])
        if motion_id in labels:
            pools[labels[motion_id]].append(index)
        else:
            excluded.append(motion_id)
    rng = random.Random(seed)
    for label in sorted(pools):
        pools[label].sort(key=lambda i: str(items[i]["motion_id"]))
        rng.shuffle(pools[label])
    target = sum(map(len, pools.values()))
    if max_samples is not None:
        if int(max_samples) < 2:
            raise ValueError("epoch_eval.max_samples must be null or at least 2.")
        target = min(target, int(max_samples))
    selected = []
    while len(selected) < target:
        active = sorted(label for label in pools if pools[label])
        rng.shuffle(active)
        for label in active:
            if len(selected) == target:
                break
            selected.append(pools[label].pop())
    if len(selected) < 2:
        raise ValueError("FID needs at least two validation items covered by the classifier dictionary.")
    return selected, excluded


@contextmanager
def evaluation_context(model, seed):
    """Isolate generation from training, including its mutable DDIM scheduler."""
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    modes = [(module, module.training) for module in model.modules()]
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    original_scheduler = model.scheduler
    had_debug = hasattr(model, "last_debug_info")
    previous_debug = getattr(model, "last_debug_info", None)
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            model.scheduler = copy.deepcopy(original_scheduler)
            model.eval()
            # Guidance differentiates w.r.t. z, without accumulating parameter gradients.
            for parameter, _ in flags:
                parameter.requires_grad_(False)
            yield
    finally:
        model.scheduler = original_scheduler
        if had_debug:
            model.last_debug_info = previous_debug
        elif hasattr(model, "last_debug_info"):
            del model.last_debug_info
        for parameter, flag in flags:
            parameter.requires_grad_(flag)
        for module, mode in modes:
            module.training = mode
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def summarize_metrics(real, generated, correct, count):
    """One FID over all embeddings; SRA is a sample-weighted top-1 percentage."""
    from style_salad.evaluation.metrics import (
        calculate_activation_statistics_np, calculate_frechet_distance_np,
    )

    real = np.asarray(real, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    if real.ndim != 2 or real.shape != generated.shape or len(real) < 2:
        raise ValueError("Expected matching N x D embedding arrays, with N >= 2.")
    if not np.isfinite(real).all() or not np.isfinite(generated).all():
        raise FloatingPointError("Nonfinite evaluation embeddings.")
    if count != len(real) or not 0 <= correct <= count:
        raise ValueError("SRA and FID sample counts disagree.")
    mean_real, cov_real = calculate_activation_statistics_np(real)
    mean_gen, cov_gen = calculate_activation_statistics_np(generated)
    fid = float(calculate_frechet_distance_np(mean_real, cov_real, mean_gen, cov_gen))
    if not math.isfinite(fid) or fid < -1e-3:
        raise FloatingPointError(f"Invalid FID: {fid}")
    return {"SRA": 100.0 * correct / count, "FID": max(0.0, fid)}


class EpochEvaluator:
    def __init__(self, config, validation_state, device):
        import torch
        from torch.utils.data import DataLoader, Subset
        from style_salad.evaluation.evaluator_wrapper import StyleClassification
        from salad.models.t2m_eval_wrapper import build_evaluators

        self.device = torch.device(device)
        self.options = config["epoch_eval"]
        self.seed = int(self.options.get("seed", config["random_seed"]))
        self.batch_size = int(self.options.get("batch_size", 8))
        if self.batch_size < 1:
            raise ValueError("epoch_eval.batch_size must be positive.")
        self.num_steps = int(self.options.get("num_inference_steps", 50))
        if not 1 <= self.num_steps <= 1000:
            raise ValueError("epoch_eval.num_inference_steps must be in [1, 1000].")
        self.directory = Path(config["result_dir"]) / "epoch_eval"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.dataset = validation_state["loader"].dataset
        if getattr(self.dataset, "seed", None) is None:
            raise ValueError("Epoch evaluation requires the fixed-crop validation DatasetView.")
        nclasses = int(config.get("style_classifier_nclasses", 47))
        dictionary = config.get("style_name_dict_path", "dataset/100style/100STYLE_name_dict_Filter.txt")
        self.labels = classifier_labels(dictionary, nclasses)
        selected, excluded = select_samples(
            self.dataset.items, self.labels, self.options.get("max_samples", 256), self.seed,
        )
        self.indices = selected
        self.loader = DataLoader(
            Subset(self.dataset, selected), batch_size=self.batch_size,
            shuffle=False, drop_last=False, num_workers=0,
            generator=torch.Generator().manual_seed(self.seed),
        )
        self.source_mean = torch.as_tensor(self.dataset.mean, device=self.device, dtype=torch.float32)
        self.source_std = torch.as_tensor(self.dataset.std, device=self.device, dtype=torch.float32)
        self.style_mean = self._stat(config.get("style_mean_path", "dataset/100style/Mean.npy"))
        self.style_std = self._stat(config.get("style_std_path", "dataset/100style/Std.npy"))
        self.eval_mean = self._stat(config.get("eval_mean_path", "checkpoints/t2m/Comp_v6_KLD01/meta/mean.npy"))
        self.eval_std = self._stat(config.get("eval_std_path", "checkpoints/t2m/Comp_v6_KLD01/meta/std.npy"))
        for value in (self.source_mean, self.source_std, self.style_mean, self.style_std,
                      self.eval_mean, self.eval_std):
            if value.shape != (263,) or not torch.isfinite(value).all():
                raise ValueError("Evaluation normalization stats must contain 263 finite features.")
        if any(torch.any(value <= 0) for value in (self.source_std, self.style_std, self.eval_std)):
            raise ValueError("Normalization standard deviations must be positive.")

        self.classifier = StyleClassification(nclasses=nclasses).to(self.device)
        classifier_path = config.get("style_classifier_path", "checkpoints/style_classifier/style_classifier.pt")
        self.classifier.load_state_dict(torch.load(classifier_path, map_location=self.device, weights_only=True))
        text_enc, self.motion_enc, self.movement_enc = build_evaluators({
            "dataset_name": "t2m", "device": self.device,
            "dim_word": 300, "dim_pos_ohot": 15, "dim_motion_hidden": 1024,
            "dim_text_hidden": 512, "dim_coemb_hidden": 512, "dim_pose": 263,
            "dim_movement_enc_hidden": 512, "dim_movement_latent": 512,
            "checkpoints_dir": config.get("t2m_evaluator_checkpoint_dir", "checkpoints"),
            "unit_length": 4,
        })
        del text_enc
        for module in (self.classifier, self.motion_enc, self.movement_enc):
            module.to(self.device).eval().requires_grad_(False)
        self.guidance = {"num_inference_steps": self.num_steps}
        if config.get("model", {}).get("recompute_v_guided", False):
            self.guidance["recompute_v_guided"] = True
        protocol = {
            "schema": 1, "split": "100STYLE validation", "seed": self.seed,
            "crop_seed": self.dataset.seed, "batch_size": self.batch_size,
            "guidance": self.guidance,
            "model_guidance": {key: value for key, value in config["model"].items()
                               if "guidance" in key or key in ("text_weight", "style_weight")},
            "samples": [{"motion_id": self.dataset.items[i]["motion_id"],
                         "classifier_label": self.labels[self.dataset.items[i]["motion_id"]]}
                        for i in selected],
            "excluded_unrecognized_motion_ids": excluded,
            "dataset_split_sha256": hashlib.sha256(
                (Path(validation_state["directory"]) / "split.json").read_bytes()).hexdigest(),
            "classifier_dictionary_sha256": hashlib.sha256(Path(dictionary).read_bytes()).hexdigest(),
            "classifier_path": str(classifier_path),
            "fid_target": "Real held-out 100STYLE clips, in T2M evaluator embedding space",
            "SRA_unit": "percent (top-1)",
        }
        path = self.directory / "protocol.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("An incompatible epoch evaluation protocol exists; use a new run.")
        path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
        self.real_embeddings = None
        print(f"[epoch eval] Fixed samples={len(selected)}, unsupported={len(excluded)}, "
              f"batch_size={self.batch_size}, diffusion_steps={self.num_steps}")

    def _stat(self, path):
        import torch
        return torch.as_tensor(np.load(path), device=self.device, dtype=torch.float32)

    def _physical(self, features):
        return features.float() * self.source_std + self.source_mean

    def _embedding(self, physical, lengths):
        import torch
        features = (physical - self.eval_mean) / self.eval_std
        order = torch.argsort(lengths, descending=True)
        movement = self.movement_enc(features[order, ..., :-4])
        embedding = self.motion_enc(movement, lengths[order] // 4)
        return embedding.detach().flatten(1).float().cpu().numpy()

    def run_epoch(self, model, epoch, writer):
        import torch
        from tqdm import tqdm

        real_batches, generated_batches = [], []
        correct, count = 0, 0
        started = time.perf_counter()
        with evaluation_context(model, self.seed):
            for captions, motions, lengths, _ in tqdm(self.loader, desc=f"SRA/FID {epoch}", leave=False):
                lengths = lengths.to(self.device)
                if torch.any(lengths < 4) or torch.any(lengths % 4 != 0):
                    raise ValueError("T2M evaluation requires lengths >= 4 divisible by 4.")
                motions = motions.to(self.device).float()[:, :int(lengths.max())]
                # Sampling guidance needs gradients for the latent z even in eval mode.
                # No backward()/optimizer.step() is performed, and parameters are frozen.
                with torch.enable_grad(), torch.autocast(device_type=self.device.type, enabled=False):
                    generated = model.generate(
                        motions, list(captions), lengths, lengths, guidance=self.guidance,
                    )[0].detach().float()
                if generated.shape != motions.shape or not torch.isfinite(generated).all():
                    raise ValueError("generate() must return finite [B, T, 263] features in training normalization.")
                with torch.no_grad():
                    generated_physical = self._physical(generated)
                    style_features = (generated_physical - self.style_mean) / self.style_std
                    logits = self.classifier(style_features, lengths=lengths.tolist())
                    selected_batch = self.indices[count:count + len(captions)]
                    targets = torch.tensor([
                        self.labels[self.dataset.items[i]["motion_id"]] for i in selected_batch
                    ], device=self.device)
                    correct += int((logits.argmax(dim=-1) == targets).sum())
                    generated_batches.append(self._embedding(generated_physical, lengths))
                    if self.real_embeddings is None:
                        real_batches.append(self._embedding(self._physical(motions), lengths))
                count += len(captions)
        if self.real_embeddings is None:
            self.real_embeddings = np.concatenate(real_batches)
        values = summarize_metrics(
            self.real_embeddings, np.concatenate(generated_batches), correct, count,
        )
        elapsed = time.perf_counter() - started
        record_epoch(self.directory, epoch, values, count, elapsed, writer)
        print(f"Epoch {epoch} | SRA: {values['SRA']:.2f}% | FID: {values['FID']:.4f} "
              f"| n={count} | eval: {elapsed:.1f}s")
        return values

    def save_curves(self, writer=None):
        return save_curves(self.directory, writer)


def prepare_epoch_evaluator(config, validation_state, model, device):
    if not config.get("epoch_eval", {}).get("enabled", False):
        return None
    if validation_state is None:
        raise ValueError("Enable held-out validation before enabling epoch_eval.")
    seed = int(config["epoch_eval"].get("seed", config["random_seed"]))
    # Loading evaluator weights also consumes RNG; isolate initialization too.
    with evaluation_context(model, seed):
        return EpochEvaluator(config, validation_state, device)


def record_epoch(directory, epoch, values, count, seconds, writer):
    path = Path(directory) / "metrics.csv"
    fields = ["epoch", "SRA", "FID", "num_samples", "seconds"]
    rows = []
    if path.exists():
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    if rows and epoch <= int(rows[-1]["epoch"]):
        raise ValueError("Epoch metrics already exist. Use a new config/run for a new training.")
    with path.open("a", newline="") as handle:
        output = csv.DictWriter(handle, fieldnames=fields)
        if not rows:
            output.writeheader()
        output.writerow({"epoch": epoch, **values, "num_samples": count, "seconds": seconds})
    if writer is not None:
        for name in ("SRA", "FID"):
            writer.add_scalar(f"Eval/{name}", values[name], epoch)
        writer.flush()


def save_curves(directory, writer=None):
    """Export after training, including on an interrupted run's finally block."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    directory = Path(directory)
    path = directory / "metrics.csv"
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return []
    epochs = [int(row["epoch"]) for row in rows]
    files = []
    for name, ylabel in (("SRA", "SRA (%)"), ("FID", "FID")):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(epochs, [float(row[name]) for row in rows], linewidth=1.5,
                marker="o" if len(rows) < 3 else None, markersize=4)
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.25)
        if name == "SRA":
            ax.set_ylim(0, 100)
        fig.tight_layout()
        output = directory / f"{name}.png"
        fig.savefig(output, dpi=180)
        if writer is not None:
            writer.add_figure(f"Eval/Curves/{name}", fig, global_step=epochs[-1], close=False)
        plt.close(fig)
        files.append(output)
    if writer is not None:
        writer.flush()
    return files
