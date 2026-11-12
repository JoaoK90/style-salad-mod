"""SRA/FID on the 100STYLE population indexed by the training configuration.

Called from evaluation.evaluate.main when eval_set is 'training'. No optimization.
Protocol: one centered target clip per indexed item; a different original motion
of the same training style supplies the style reference. A mirrored copy of the
target is never used as its reference. Original-scale features are normalized
separately for the generator, style classifier, and T2M motion evaluator.
"""
from collections import defaultdict
from pathlib import Path
import csv
import json
import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


def _canonical(motion_id, prefixes):
    for prefix in sorted(prefixes, key=len, reverse=True):
        if prefix and motion_id.startswith(prefix):
            return motion_id[len(prefix):]
    return motion_id


def _classifier_labels(path):
    labels = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 3:
                continue
            name, label = fields[1].split("_")[0], int(fields[2])
            if name in labels and labels[name] != label:
                raise ValueError(f"Ambiguous classifier label for {name}")
            labels[name] = label
    return labels


class TrainingPairs(Dataset):
    """Reuse the actual training index, with deterministic evaluation windows."""
    def __init__(self, dataset, labels):
        self.dataset = dataset
        self.max_frames = int(dataset.max_frames)
        if self.max_frames < 40 or self.max_frames % 4:
            raise ValueError("max_frames must be at least 40 and divisible by 4")
        if not dataset.items:
            raise ValueError("The training dataset is empty")
        prefixes = dataset.mirrored_motion_prefixes
        groups = defaultdict(list)
        for index, item in enumerate(dataset.items):
            if item["style_name"] not in labels:
                raise ValueError(
                    f"No classifier label for training style {item['style_name']!r}"
                )
            groups[item["style_idx"]].append(index)
        self.references = {}
        for indices in groups.values():
            indices.sort(key=lambda i: dataset.items[i]["motion_id"])
            for position, index in enumerate(indices):
                target = _canonical(dataset.items[index]["motion_id"], prefixes)
                for offset in range(1, len(indices)):
                    ref = indices[(position + offset) % len(indices)]
                    other = _canonical(dataset.items[ref]["motion_id"], prefixes)
                    if target != other:
                        self.references[index] = ref
                        break
                else:
                    raise ValueError(
                        "A style needs two different original motions for evaluation: "
                        + dataset.items[index]["style_name"]
                    )
        self.labels = labels

    def __len__(self):
        return len(self.dataset.items)

    def _window(self, item):
        motion = self.dataset.motion_cache[item["motion_id"]]
        length = min(len(motion), self.max_frames)
        length -= length % 4
        if length < 40:
            raise ValueError(f"Clip too short: {item['motion_id']}")
        start = (len(motion) - length) // 2
        window = motion.new_zeros((self.max_frames, motion.shape[-1]))
        window[:length] = motion[start:start + length]
        return window, length, start

    def __getitem__(self, index):
        item = self.dataset.items[index]
        ref = self.dataset.items[self.references[index]]
        motion, length, start = self._window(item)
        reference, ref_length, ref_start = self._window(ref)
        content = self.dataset.idx_to_content[item["content_idx"]]
        return {
            "motion": motion, "length": length,
            "reference": reference, "ref_length": ref_length,
            "caption": self.dataset.content_prompts[content],
            "label": self.labels[ref["style_name"]],
            "motion_id": item["motion_id"], "reference_id": ref["motion_id"],
            "style": ref["style_name"], "start": start, "ref_start": ref_start,
        }


def _stats(mean_path, std_path, device):
    mean = np.load(mean_path, allow_pickle=False).reshape(-1)
    std = np.load(std_path, allow_pickle=False).reshape(-1)
    if (mean.shape != (263,) or std.shape != (263,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError(f"Invalid normalization statistics: {mean_path}, {std_path}")
    return (torch.as_tensor(mean, dtype=torch.float32, device=device)[None, None],
            torch.as_tensor(std, dtype=torch.float32, device=device)[None, None])


def _renormalize(motion, lengths, source_stats, destination_stats, total_frames):
    raw = motion * source_stats[1] + source_stats[0]
    result = (raw - destination_stats[0]) / destination_stats[1]
    if result.shape[1] > total_frames:
        result = result[:, :total_frames]
    elif result.shape[1] < total_frames:
        result = torch.nn.functional.pad(result, (0, 0, 0, total_frames - result.shape[1]))
    mask = torch.arange(total_frames, device=result.device)[None] < lengths[:, None]
    return result * mask[..., None]


def evaluate_training_set(config):
    from style_salad.data.dataset import Dataset100STYLE
    from style_salad.models.t2sm import Text2StylizedMotion
    from style_salad.evaluation.evaluator_wrapper import StyleClassification
    from style_salad.evaluation.metrics import (
        calculate_activation_statistics_np, calculate_frechet_distance_np,
    )
    from salad.models.t2m_eval_wrapper import build_evaluators

    if config["dataset"].get("class") != "Dataset100STYLE":
        raise ValueError("This evaluation mode requires Dataset100STYLE training")
    if not torch.cuda.is_available():
        raise RuntimeError("Training-set generation requires a CUDA GPU")
    device = torch.device("cuda:0")
    seed = int(config.get("random_seed", 42))
    batch_size = int(config.get("evaluation_batch_size", 32))
    steps = int(config.get("eval_num_inference_steps", 50))
    if batch_size < 1 or steps < 1:
        raise ValueError("Evaluation batch size and inference steps must be positive")
    nclasses = int(config.get("style_classifier_nclasses", 47))
    checkpoint = config.get("checkpoint_path") or str(
        Path(config["checkpoint_dir"]) / config.get("checkpoint_name", "latest.ckpt")
    )
    if not Path(checkpoint).is_file():
        raise FileNotFoundError(checkpoint)

    dataset = Dataset100STYLE(config["dataset"])
    labels = _classifier_labels(config.get(
        "style_name_dict_path", "./dataset/100style/100STYLE_name_dict_Filter.txt"
    ))
    pairs = TrainingPairs(dataset, labels)
    if len(pairs) < 2:
        raise ValueError("FID needs at least two samples")
    if any(label < 0 or label >= nclasses for label in pairs.labels.values()):
        raise ValueError("Classifier labels exceed its number of classes")
    loader = DataLoader(pairs, batch_size=batch_size, shuffle=False,
                        drop_last=False, num_workers=0)
    model_cfg = dict(config["model"])
    model_cfg.pop("class", None)
    model = Text2StylizedMotion(model_cfg).to(device)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    trainable = {name for name, parameter in model.named_parameters()
                 if parameter.requires_grad}
    missing = trainable - state.keys()
    if missing:
        raise ValueError(f"Checkpoint lacks trainable parameters: {sorted(missing)[:8]}")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Unexpected checkpoint keys: {incompatible.unexpected_keys[:8]}")
    del state
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    classifier = StyleClassification(nclasses=nclasses).to(device)
    classifier.load_state_dict(torch.load(config.get(
        "style_classifier_path", "./checkpoints/style_classifier/style_classifier.pt"
    ), map_location=device, weights_only=True))
    text_enc, motion_enc, movement_enc = build_evaluators({
        "dataset_name": "t2m", "device": device,
        "dim_word": 300, "dim_pos_ohot": 15,
        "dim_motion_hidden": 1024, "dim_text_hidden": 512,
        "dim_coemb_hidden": 512, "dim_pose": 263,
        "dim_movement_enc_hidden": 512, "dim_movement_latent": 512,
        "checkpoints_dir": config.get("t2m_evaluator_checkpoint_dir", "./checkpoints"),
        "unit_length": 4,
    })
    del text_enc
    for network in (classifier, motion_enc, movement_enc):
        network.to(device).eval()
        for parameter in network.parameters():
            parameter.requires_grad_(False)

    generator_stats = _stats(config["dataset"]["mean_path"],
                             config["dataset"]["std_path"], device)
    style_stats = _stats(config.get("style_mean_path", "./dataset/100style/Mean.npy"),
                         config.get("style_std_path", "./dataset/100style/Std.npy"), device)
    eval_stats = _stats(config.get("eval_mean_path", "./checkpoints/t2m/Comp_v6_KLD01/meta/mean.npy"),
                        config.get("eval_std_path", "./checkpoints/t2m/Comp_v6_KLD01/meta/std.npy"), device)
    real_embeddings, generated_embeddings, manifest = [], [], []
    correct = count = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"[Training eval] {len(pairs)} indexed items; checkpoint={checkpoint}")
    print("[Training eval] Real comparison: 100STYLE training clips; no weight updates")

    for batch in tqdm(loader, desc="Evaluating training set"):
        motions = batch["motion"].to(device)
        references = batch["reference"].to(device)
        lengths = batch["length"].to(device)
        ref_lengths = batch["ref_length"].to(device)
        # Remove padding beyond the longest valid reference in this batch.
        max_ref_frames = int(ref_lengths.max().item())
        references = references[:, :max_ref_frames].contiguous()
        wanted = batch["label"].to(device)
        try:
            # Style guidance differentiates the latent; network weights stay frozen.
            guidance = {"num_inference_steps": steps}
            if model_cfg.get("recompute_v_guided", False):
                guidance["recompute_v_guided"] = True
            with torch.enable_grad():
                generated = model.generate(
                    references, list(batch["caption"]), lengths, ref_lengths,
                    guidance=guidance,
                )[0].detach()
            if (generated.ndim != 3 or generated.shape[0] != len(lengths)
                    or generated.shape[-1] != 263 or not torch.isfinite(generated).all()):
                raise RuntimeError("Generation returned invalid motion features")
            if generated.shape[1] < int(lengths.max()):
                raise RuntimeError("Generation returned too few frames")
            with torch.no_grad():
                classifier_input = _renormalize(
                    generated, lengths, generator_stats, style_stats, pairs.max_frames
                )
                predicted = classifier(classifier_input).argmax(dim=1)
                correct += int((predicted == wanted).sum())
                count += len(lengths)
                order = torch.argsort(lengths, descending=True)
                encoder_lengths = lengths[order] // 4
                for features, destination in ((motions, real_embeddings),
                                              (generated, generated_embeddings)):
                    normalized = _renormalize(
                        features, lengths, generator_stats, eval_stats, pairs.max_frames
                    )[order]
                    embedded = motion_enc(movement_enc(normalized[..., :-4]), encoder_lengths)
                    destination.append(embedded.detach().cpu().numpy())
            for index in range(len(lengths)):
                manifest.append({
                    "motion_id": batch["motion_id"][index],
                    "reference_id": batch["reference_id"][index],
                    "style": batch["style"][index], "caption": batch["caption"][index],
                    "frames": int(batch["length"][index]),
                    "reference_frames": int(batch["ref_length"][index]),
                    "start_after_drop_first": int(batch["start"][index]),
                    "reference_start_after_drop_first": int(batch["ref_start"][index]),
                })
        finally:
            model.denoiser.remove_clip_cache()
            model.denoiser.clear_hyper_lora_cache()

    real = np.concatenate(real_embeddings).astype(np.float64)
    generated = np.concatenate(generated_embeddings).astype(np.float64)
    if not np.isfinite(real).all() or not np.isfinite(generated).all():
        raise RuntimeError("Motion encoder produced invalid embeddings")
    real_mean, real_cov = calculate_activation_statistics_np(real)
    gen_mean, gen_cov = calculate_activation_statistics_np(generated)
    fid = float(calculate_frechet_distance_np(real_mean, real_cov, gen_mean, gen_cov))
    if not np.isfinite(fid):
        raise RuntimeError("FID is not finite")
    row = {
        "run": config["run_name"], "eval_set": "training_100style",
        "checkpoint": str(Path(checkpoint).resolve()), "n_samples": count,
        "seed": seed, "batch_size": batch_size, "inference_steps": steps,
        "style_weight": model_cfg.get("style_weight"),
        "style_guidance": model_cfg.get("style_guidance"),
        "FID": fid, "SRA": 100.0 * correct / count,
    }
    output = Path(config.get("evaluation_dir", "./artifacts/evaluation"))
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / config.get("csv_name", "metrics_training.csv")
    exists = csv_path.exists() and csv_path.stat().st_size > 0
    if exists:
        with csv_path.open(newline="", encoding="utf-8") as handle:
            if next(csv.reader(handle), None) != list(row):
                raise ValueError("Existing CSV has a different schema; choose a new csv_name")
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    manifest_path = csv_path.with_suffix(".samples.json")
    manifest_path.write_text(json.dumps({
        "protocol": "training_100style_centered_other_original_same_style",
        "dataset_config": config["dataset"], "metrics": row, "samples": manifest,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Training eval] FID={fid:.6f}; SRA={row['SRA']:.2f}%; n={count}")
    print(f"[Training eval] CSV: {csv_path}")
    print(f"[Training eval] Sample manifest: {manifest_path}")
    return row
