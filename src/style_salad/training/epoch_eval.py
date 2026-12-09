"""SRA/FID of generated motions after each epoch, on a fixed subset of the validation clips.

Each selected clip is regenerated from its own caption, in its own style (the clip itself is
the style reference). SRA is the top-1 accuracy of the style classifier; FID compares the T2M
embeddings of the generated and real clips. Results go to ``<result_dir>/epoch_eval``.
"""
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import MaxNLocator
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from style_salad.evaluation.evaluators import (
    CLASSIFIER_PATH, LABELS_PATH, FeatureNormalization, configured_classifier, configured_normalization,
    load_t2m_evaluators, motion_embeddings,
)
from style_salad.evaluation.metrics import fid_and_sra
from style_salad.utils.random_state import evaluation_mode, isolated_rng
from style_salad.utils.tables import append_row


def select_samples(items, label_of_motion, max_samples, seed):
    """Up to ``max_samples`` clip indices, round-robin over the classifier classes in a seeded order.

    Clips unknown to the classifier are skipped -> (selected indices, skipped motion ids).
    """
    pools, excluded = defaultdict(list), []
    for index, clip in enumerate(items):
        if clip.motion_id in label_of_motion:
            pools[label_of_motion[clip.motion_id]].append(index)
        else:
            excluded.append(clip.motion_id)
    rng = random.Random(seed)
    for label in sorted(pools):
        pools[label].sort(key=lambda i: items[i].motion_id)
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


class EpochEvaluator:
    """Config section ``epoch_eval``: enabled, seed, batch_size (8), num_inference_steps (50), max_samples (256)."""

    def __init__(self, config, validation, device):
        options = config["epoch_eval"]
        self.device = torch.device(device)
        self.seed = int(options.get("seed", config["random_seed"]))
        self.batch_size = int(options.get("batch_size", 8))
        if self.batch_size < 1:
            raise ValueError("epoch_eval.batch_size must be positive.")
        self.num_steps = int(options.get("num_inference_steps", 50))
        self.every = int(options.get("every", 1))  # evaluate every N epochs (and at the last one)
        if not 1 <= self.num_steps <= 1000:
            raise ValueError("epoch_eval.num_inference_steps must be in [1, 1000].")
        self.directory = Path(config["result_dir"]) / "epoch_eval"
        self.directory.mkdir(parents=True, exist_ok=True)

        clips = validation.dataset
        self.classifier, labels = configured_classifier(config, self.device)
        selected, excluded = select_samples(clips.items, labels.label, options.get("max_samples", 256), self.seed)
        self.targets = torch.tensor([labels.label[clips.items[i].motion_id] for i in selected])
        self.loader = DataLoader(Subset(clips, selected), batch_size=self.batch_size, shuffle=False,
                                 drop_last=False, num_workers=0,
                                 generator=torch.Generator().manual_seed(self.seed))
        self.generator_stats = FeatureNormalization(config["dataset"]["mean_path"], config["dataset"]["std_path"],
                                                    self.device)
        self.style_stats = configured_normalization(config, "style", self.device)
        self.eval_stats = configured_normalization(config, "eval", self.device)
        _, self.motion_encoder, self.movement_encoder = load_t2m_evaluators(
            self.device, config.get("t2m_evaluator_checkpoint_dir", "checkpoints"))
        self.real_embeddings = None  # computed once: the real clips never change

        guidance = {"num_inference_steps": self.num_steps}
        if config["model"].get("recompute_v_guided", False):
            guidance["recompute_v_guided"] = True
        dictionary = config.get("style_name_dict_path", LABELS_PATH)
        protocol = {
            "schema": 1, "split": "100STYLE validation", "seed": self.seed,
            "crop_seed": clips.crop_seed, "batch_size": self.batch_size,
            "guidance": guidance,
            "model_guidance": {key: value for key, value in config["model"].items()
                               if "guidance" in key or key in ("text_weight", "style_weight")},
            "samples": [{"motion_id": clip.motion_id, "classifier_label": labels.label[clip.motion_id]}
                        for clip in (clips.items[i] for i in selected)],
            "excluded_unrecognized_motion_ids": excluded,
            "dataset_split_sha256": hashlib.sha256((validation.directory / "split.json").read_bytes()).hexdigest(),
            "classifier_dictionary_sha256": hashlib.sha256(Path(dictionary).read_bytes()).hexdigest(),
            "classifier_path": str(config.get("style_classifier_path", CLASSIFIER_PATH)),
            "fid_target": "Real held-out 100STYLE clips, in T2M evaluator embedding space",
            "SRA_unit": "percent (top-1)",
        }
        path = self.directory / "protocol.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("An incompatible epoch evaluation protocol exists; use a new run.")
        path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
        print(f"[epoch eval] Fixed samples={len(selected)}, unsupported={len(excluded)}, "
              f"batch_size={self.batch_size}, diffusion_steps={self.num_steps}")

    def run_epoch(self, model, epoch, writer=None):
        """Generate, score and record one epoch; random generators seeded with ``seed`` and restored after."""
        started = time.perf_counter()
        real, generated_embeddings = [], []
        correct = count = 0
        with isolated_rng(self.seed), evaluation_mode(model), torch.no_grad():
            for captions, motions, lengths, _ in tqdm(self.loader, desc=f"SRA/FID {epoch}", leave=False):
                lengths = lengths.to(self.device)
                if torch.any(lengths < 4) or torch.any(lengths % 4 != 0):
                    raise ValueError("T2M evaluation requires lengths >= 4 divisible by 4.")
                motions = motions.to(self.device).float()[:, :int(lengths.max())]
                generated = model.generate(motions, list(captions), lengths, lengths,
                                           num_inference_steps=self.num_steps)
                if not torch.isfinite(generated).all():
                    raise FloatingPointError("generate() returned nonfinite features.")
                physical = self.generator_stats.to_physical(generated)
                logits = self.classifier(self.style_stats.normalize(physical), lengths=lengths.tolist())
                targets = self.targets[count:count + len(captions)].to(self.device)
                correct += int((logits.argmax(dim=-1) == targets).sum())
                count += len(captions)
                generated_embeddings.append(self._embeddings(physical, lengths))
                if self.real_embeddings is None:
                    real.append(self._embeddings(self.generator_stats.to_physical(motions), lengths))
        if self.real_embeddings is None:
            self.real_embeddings = np.concatenate(real)
        values = fid_and_sra(self.real_embeddings, np.concatenate(generated_embeddings), correct, count)
        elapsed = time.perf_counter() - started
        record_epoch(self.directory, epoch, values, count, elapsed, writer)
        print(f"Epoch {epoch} | SRA: {values['SRA']:.2f}% | FID: {values['FID']:.4f} "
              f"| n={count} | eval: {elapsed:.1f}s")
        return values

    def _embeddings(self, physical, lengths):
        return motion_embeddings(self.motion_encoder, self.movement_encoder, self.eval_stats.normalize(physical),
                                 lengths)

    def save_curves(self, writer=None):
        return save_curves(self.directory, writer)


def prepare_epoch_evaluator(config, validation, device):
    """The per-epoch evaluator, or None when ``epoch_eval.enabled`` is false."""
    options = config.get("epoch_eval", {})
    if not options.get("enabled", False):
        return None
    if validation is None:
        raise ValueError("Enable held-out validation before enabling epoch_eval.")
    # Building the evaluator networks draws random numbers: keep them out of the training stream.
    with isolated_rng(int(options.get("seed", config["random_seed"]))):
        return EpochEvaluator(config, validation, device)


def record_epoch(directory, epoch, values, count, seconds, writer):
    path = Path(directory) / "metrics.csv"
    rows = []
    if path.exists():
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    if rows and epoch <= int(rows[-1]["epoch"]):
        raise ValueError("Epoch metrics already exist. Use a new config/run for a new training.")
    append_row(path, {"epoch": epoch, "SRA": values["SRA"], "FID": values["FID"],
                      "num_samples": count, "seconds": seconds})
    if writer is not None:
        for name in ("SRA", "FID"):
            writer.add_scalar(f"Eval/{name}", values[name], epoch)
        writer.flush()


def save_curves(directory, writer=None):
    """SRA.png and FID.png over the epochs of metrics.csv (also called after an interrupted run)."""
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
