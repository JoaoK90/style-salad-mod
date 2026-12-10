"""Held-out validation: a fixed, leak-free split of 100STYLE and per-epoch validation losses."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from style_salad.data.sampler import TrainSampler
from style_salad.data.splits import ClipSubset, fixed_validation_batches, grouped_split
from style_salad.utils.random_state import evaluation_mode, isolated_rng

REDUCTIONS = ("Scaled", "Norm", "Raw")


@dataclass
class ValidationSet:
    dataset: ClipSubset   # validation clips with fixed crops
    loader: DataLoader    # fixed, style-balanced batches
    seed: int
    directory: Path       # <result_dir>/validation


def training_loaders(config, dataset):
    """-> (train_dataset, train_loader, ValidationSet or None).

    With ``validation.enabled`` the clips are split by recording (test recordings excluded)
    and the split is saved to ``<result_dir>/validation/split.json``; an existing, different
    split for the same run is an error.
    """
    sampler_cfg = config["sampler"]
    options = config.get("validation", {})
    if not options.get("enabled", False):
        return dataset, DataLoader(dataset, batch_sampler=TrainSampler(sampler_cfg, dataset)), None

    seed = int(options.get("seed", config["random_seed"]))
    test_ids, test_file = [], None
    if options.get("exclude_test", True):
        test_file = Path(options.get("test_split_file") or config.get("eval_style_split_file", ""))
        if not test_file.is_file():
            raise FileNotFoundError("The 100STYLE test ID list is missing: " + str(test_file))
        test_ids = [line.strip() for line in test_file.read_text().splitlines() if line.strip()]
    train_indices, val_indices, audit = grouped_split(
        dataset.items, float(config.get("valid_size", 0.1)), seed, test_ids,
        int(options.get("min_train_groups", 1)), int(options.get("min_val_groups", 1)),
    )
    train_set = ClipSubset(dataset, train_indices)
    val_set = ClipSubset(dataset, val_indices, crop_seed=seed)
    batch_size = int(sampler_cfg["batch_size"])
    if len(train_set) < batch_size:
        raise ValueError("The training subset is smaller than one complete training batch.")
    batches = fixed_validation_batches(val_set.items, batch_size, int(sampler_cfg["samples_per_style"]), seed)

    directory = Path(config["result_dir"]) / "validation"
    manifest_path = _save_split(directory, config, dataset, seed, test_file, test_ids, audit,
                                train_set, val_set, batches)
    train_loader = DataLoader(train_set, batch_sampler=TrainSampler(sampler_cfg, train_set))
    # A private generator: iterating the validation loader never consumes the training CPU RNG.
    val_loader = DataLoader(val_set, batch_sampler=batches, num_workers=0,
                            generator=torch.Generator().manual_seed(seed))
    print(f"[validation] train={len(train_set)} val={len(val_set)} "
          f"val_fraction={audit['actual_item_fraction']:.1%} "
          f"excluded_test_items={audit['test_items_excluded']} batches={len(batches)}")
    if audit["train_only_strata"]:
        print("[validation] Some label groups have too few recordings and remain in train; see split.json.")
    print(f"[validation] Fixed protocol saved to {manifest_path}")
    return train_set, train_loader, ValidationSet(val_set, val_loader, seed, directory)


def _save_split(directory, config, dataset, seed, test_file, test_ids, audit, train_set, val_set, batches):
    # "source_motion_id" always equals "motion_id"; it stays in the fingerprint of earlier runs.
    fingerprint_items = [
        {"motion_id": c.motion_id, "source_motion_id": c.motion_id, "style_idx": c.style_idx,
         "content_idx": c.content_idx, "length": c.length, "mirrored": c.mirrored}
        for c in dataset.items
    ]
    manifest = {
        "schema": 1, "seed": seed,
        "dataset_fingerprint": hashlib.sha256(json.dumps(fingerprint_items, sort_keys=True).encode()).hexdigest(),
        "dataset_config": config["dataset"], "sampler_config": config["sampler"],
        "test_split_file": str(test_file) if test_file is not None else None,
        "test_ids_sha256": hashlib.sha256("\n".join(sorted(test_ids)).encode()).hexdigest(),
        "audit": audit,
        "train_motion_ids": [c.motion_id for c in train_set.items],
        "val_motion_ids": [c.motion_id for c in val_set.items],
        "fixed_val_batches": batches,
        "validation_draws": sum(map(len, batches)),
        "mean_reduction": "mean of full balanced batch losses; repeated views are included",
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "split.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(manifest, sort_keys=True)):
        raise ValueError("An incompatible split already exists. Use a new result_dir/run_name.")
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def run_validation_epoch(model, objective, validation, device, epoch, writer, autocast, train_values):
    """Mean (scaled, norm, raw) validation losses, logged to TensorBoard and loss_history.csv.

    Runs with every random generator seeded from ``validation.seed`` and restored afterwards.
    ``train_values`` holds this epoch's training means, written next to the validation ones.
    """
    sums = defaultdict(lambda: [0.0, 0.0, 0.0])
    n_batches = 0
    with isolated_rng(validation.seed), evaluation_mode(model), torch.no_grad():
        for captions, motions, num_frames, style_idxs in tqdm(validation.loader, desc=f"Val {epoch}", leave=False):
            with autocast():
                outputs = model(captions, motions.to(device), num_frames.to(device), style_idxs.to(device))
                _, values = objective(model, outputs)
            for name, triple in values.items():
                for i, value in enumerate(triple):
                    scalar = float(value.item())
                    if not math.isfinite(scalar):
                        raise FloatingPointError(f"Nonfinite validation loss: {name}, slot {i}, epoch {epoch}.")
                    sums[name][i] += scalar
            n_batches += 1
    if not n_batches:
        raise ValueError("The validation loader produced no batches.")

    means = {name: tuple(v / n_batches for v in values) for name, values in sums.items()}
    names = tuple(name for name in objective.config if name in means)
    means["Total"] = tuple(sum(means[name][i] for name in names) for i in range(3))
    if writer is not None:
        for name, values in means.items():
            for reduction, value in zip(REDUCTIONS, values):
                writer.add_scalar(f"Val/{reduction}/{name}", value, epoch)
        for name, train in train_values.items():
            if name in means:
                writer.add_scalars(f"Compare/Scaled/{name}", {"train": float(train[0]), "val": means[name][0]}, epoch)
        writer.flush()

    csv_path = validation.directory / "loss_history.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as handle:
        table = csv.writer(handle)
        if new_file:
            table.writerow(["epoch", "phase", "loss", "scaled", "norm", "raw"])
        for phase, values in (("train", train_values), ("val", means)):
            for name, row in sorted(values.items()):
                table.writerow([epoch, phase, name, *map(float, row)])
    total = means["Total"]
    print(f"Epoch {epoch} | Val scaled: {total[0]:.6f} | Val norm: {total[1]:.6f} | Val raw: {total[2]:.6f}")
    return means
