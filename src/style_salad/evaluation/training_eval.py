"""SRA/FID on the 100STYLE clips of the training configuration (``eval_set: training``).

Protocol: every indexed clip is centered in a ``max_frames`` window and regenerated from its
caption in the style of a reference: another recording of the same style (never a mirrored
copy of the clip itself). The real clips are the FID reference. No weights are updated.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from style_salad.config import checkpoint_path
from style_salad.data.splits import recording_id
from style_salad.data.style100 import Dataset100STYLE
from style_salad.evaluation.evaluators import (
    FeatureNormalization, configured_classifier, configured_normalization, load_t2m_evaluators,
    motion_embeddings, renormalize,
)
from style_salad.evaluation.metrics import fid_and_sra
from style_salad.models.checkpoints import load_checkpoint
from style_salad.models.t2sm import Text2StylizedMotion
from style_salad.utils.random_state import set_seed
from style_salad.utils.tables import append_row


class TrainingPairs(Dataset):
    """Every clip of ``dataset`` with a fixed reference: the next recording (by motion id) of its style."""

    def __init__(self, dataset, label_of_style):
        self.dataset = dataset
        self.label_of_style = label_of_style
        self.max_frames = int(dataset.max_frames)
        if self.max_frames < 40 or self.max_frames % 4:
            raise ValueError("max_frames must be at least 40 and divisible by 4")
        if not dataset.items:
            raise ValueError("The training dataset is empty")
        by_style = defaultdict(list)
        for index, clip in enumerate(dataset.items):
            if clip.style_name not in label_of_style:
                raise ValueError(f"No classifier label for training style {clip.style_name!r}")
            by_style[clip.style_idx].append(index)
        self.references = {}
        for indices in by_style.values():
            indices.sort(key=lambda i: dataset.items[i].motion_id)
            for position, index in enumerate(indices):
                self.references[index] = self._next_other_recording(indices, position)

    def _next_other_recording(self, indices, position):
        items = self.dataset.items
        recording = recording_id(items[indices[position]].motion_id)
        for offset in range(1, len(indices)):
            candidate = indices[(position + offset) % len(indices)]
            if recording_id(items[candidate].motion_id) != recording:
                return candidate
        raise ValueError("A style needs two different original motions for evaluation: "
                         + items[indices[position]].style_name)

    def __len__(self):
        return len(self.dataset.items)

    def _window(self, clip):
        """The dataset's centered crop, zero-padded to max_frames -> (window, length, start)."""
        motion, start = self.dataset.centered_window(clip)
        length = len(motion)
        if length < 40 or length % 4:
            raise ValueError(f"Evaluation needs at least 40 frames, a multiple of 4: {clip.motion_id}")
        window = motion.new_zeros((self.max_frames, motion.shape[-1]))
        window[:length] = motion
        return window, length, start

    def __getitem__(self, index):
        clip = self.dataset.items[index]
        reference = self.dataset.items[self.references[index]]
        motion, length, start = self._window(clip)
        reference_motion, reference_length, reference_start = self._window(reference)
        return {
            "motion": motion, "length": length,
            "reference": reference_motion, "ref_length": reference_length,
            "caption": self.dataset.caption(clip),
            "label": self.label_of_style[reference.style_name],
            "motion_id": clip.motion_id, "reference_id": reference.motion_id,
            "style": reference.style_name, "start": start, "ref_start": reference_start,
        }


def fit_frames(features, lengths, total_frames):
    """Trim or zero-pad to ``total_frames`` frames and zero every frame after each length."""
    if features.shape[1] > total_frames:
        features = features[:, :total_frames]
    elif features.shape[1] < total_frames:
        features = F.pad(features, (0, 0, 0, total_frames - features.shape[1]))
    valid = torch.arange(total_frames, device=features.device)[None] < lengths[:, None]
    return features * valid[..., None]


def evaluate_training_set(config):
    if not torch.cuda.is_available():
        raise RuntimeError("Training-set generation requires a CUDA GPU")
    device = torch.device("cuda:0")
    seed = int(config.get("random_seed", 42))
    batch_size = int(config.get("evaluation_batch_size", 32))
    steps = int(config.get("eval_num_inference_steps", 50))
    if batch_size < 1 or steps < 1:
        raise ValueError("Evaluation batch size and inference steps must be positive")
    checkpoint = checkpoint_path(config)

    dataset = Dataset100STYLE(config["dataset"])
    model = Text2StylizedMotion.from_config(config["model"], device)
    load_checkpoint(model, checkpoint)
    model.eval().requires_grad_(False)
    classifier, labels = configured_classifier(config, device)
    pairs = TrainingPairs(dataset, labels.label_of_style())
    if len(pairs) < 2:
        raise ValueError("FID needs at least two samples")
    loader = DataLoader(pairs, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)
    _, motion_encoder, movement_encoder = load_t2m_evaluators(
        device, config.get("t2m_evaluator_checkpoint_dir", "./checkpoints"))
    generator_stats = FeatureNormalization(config["dataset"]["mean_path"], config["dataset"]["std_path"], device)
    style_stats = configured_normalization(config, "style", device)
    eval_stats = configured_normalization(config, "eval", device)

    set_seed(seed)
    print(f"[Training eval] {len(pairs)} indexed items; checkpoint={checkpoint}")
    print("[Training eval] Real comparison: 100STYLE training clips; no weight updates")
    real_embeddings, generated_embeddings, samples = [], [], []
    correct = 0
    for batch in tqdm(loader, desc="Evaluating training set"):
        lengths = batch["length"].to(device)
        reference_lengths = batch["ref_length"].to(device)
        # Remove the padding beyond the longest reference of this batch.
        references = batch["reference"].to(device)[:, :int(reference_lengths.max())].contiguous()
        generated = model.generate(references, list(batch["caption"]), lengths, reference_lengths,
                                   num_inference_steps=steps)
        if not torch.isfinite(generated).all():
            raise FloatingPointError("Generation returned nonfinite motion features")
        with torch.no_grad():
            classifier_input = fit_frames(renormalize(generated, generator_stats, style_stats),
                                          lengths, pairs.max_frames)
            correct += int((classifier(classifier_input).argmax(dim=1) == batch["label"].to(device)).sum())
            for features, destination in ((batch["motion"].to(device), real_embeddings),
                                          (generated, generated_embeddings)):
                normalized = fit_frames(renormalize(features, generator_stats, eval_stats), lengths, pairs.max_frames)
                destination.append(motion_embeddings(motion_encoder, movement_encoder, normalized, lengths))
        for i in range(len(lengths)):
            samples.append({
                "motion_id": batch["motion_id"][i], "reference_id": batch["reference_id"][i],
                "style": batch["style"][i], "caption": batch["caption"][i],
                "frames": int(batch["length"][i]), "reference_frames": int(batch["ref_length"][i]),
                "start_after_drop_first": int(batch["start"][i]),
                "reference_start_after_drop_first": int(batch["ref_start"][i]),
            })

    metrics = fid_and_sra(np.concatenate(real_embeddings), np.concatenate(generated_embeddings),
                          correct, len(samples))
    row = {
        "run": config["run_name"], "eval_set": "training_100style",
        "checkpoint": str(Path(checkpoint).resolve()), "n_samples": len(samples),
        "seed": seed, "batch_size": batch_size, "inference_steps": steps,
        "style_weight": config["model"].get("style_weight"),
        "style_guidance": config["model"].get("style_guidance"),
        "FID": metrics["FID"], "SRA": metrics["SRA"],
    }
    csv_path = append_row(Path(config.get("evaluation_dir", "./artifacts/evaluation"))
                          / config.get("csv_name", "metrics_training.csv"), row)
    manifest_path = csv_path.with_suffix(".samples.json")
    manifest_path.write_text(json.dumps({
        "protocol": "training_100style_centered_other_original_same_style",
        "dataset_config": config["dataset"], "metrics": row, "samples": samples,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Training eval] FID={row['FID']:.6f}; SRA={row['SRA']:.2f}%; n={len(samples)}")
    print(f"[Training eval] CSV: {csv_path}")
    print(f"[Training eval] Sample manifest: {manifest_path}")
    return row
