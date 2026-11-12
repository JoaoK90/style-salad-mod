"""Held-out loss validation for the supplied Dataset100STYLE and trainer.

The installer copies this file to src/style_salad/training/validation.py.
Torch is imported inside runtime functions so the split can be audited on CPU
machines that do not have the training environment installed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path


def _seed(*parts):
    value = "\0".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") % (2**32)


def canonical_id(motion_id, prefixes=("M",)):
    """Identify an original recording and its prefixed mirrored copy."""
    motion_id = Path(str(motion_id)).stem
    for prefix in sorted(prefixes, key=len, reverse=True):
        if prefix and motion_id.startswith(prefix) and len(motion_id) > len(prefix):
            return motion_id[len(prefix):]
    return motion_id


def grouped_split(items, fraction, seed, prefixes=("M",), test_ids=(),
                  min_train_groups=1, min_val_groups=1):
    """Split recordings, stratifying by the set of labels a group contains.

    Mirroring can change the label (e.g. left/right). A group can therefore
    contain multiple labels. Stratifying on its whole label signature preserves
    those relationships and never divides copies of the same recording.
    """
    if not 0 < fraction < 1:
        raise ValueError("valid_size must be strictly between 0 and 1.")
    if min_train_groups < 1 or min_val_groups < 1:
        raise ValueError("Both minimum group counts must be at least 1.")
    groups = defaultdict(list)
    for i, item in enumerate(items):
        source = item.get("source_motion_id", item["motion_id"])
        groups[canonical_id(source, prefixes)].append(i)
    test_groups = {canonical_id(mid, prefixes) for mid in test_ids}
    excluded = set()
    for group, indices in groups.items():
        if group in test_groups or any(
            canonical_id(items[i]["motion_id"], prefixes) in test_groups
            for i in indices
        ):
            excluded.add(group)
    strata = defaultdict(list)
    for group, indices in groups.items():
        if group not in excluded:
            labels = tuple(sorted({int(items[i]["style_idx"]) for i in indices}))
            strata[labels].append(group)
    train_groups, val_groups = set(), set()
    train_only_strata = []
    for labels, pool in sorted(strata.items()):
        pool = sorted(pool)
        random.Random(_seed(seed, labels)).shuffle(pool)
        if len(pool) < min_train_groups + min_val_groups:
            train_groups.update(pool)
            train_only_strata.append({"labels": list(labels), "groups": len(pool)})
            continue
        n_val = max(min_val_groups, int(math.floor(len(pool) * fraction + 0.5))) #
        n_val = min(n_val, len(pool) - min_train_groups)
        val_groups.update(pool[:n_val])
        train_groups.update(pool[n_val:])
    train = sorted(i for group in train_groups for i in groups[group])
    val = sorted(i for group in val_groups for i in groups[group])
    if not train or not val:
        raise ValueError(
            "Cannot create nonempty train/val sets after filtering test IDs. "
            "Inspect the audit and the number of independent recordings per style."
        )
    train_labels = {int(items[i]["style_idx"]) for i in train}
    val_labels = {int(items[i]["style_idx"]) for i in val}
    if not val_labels <= train_labels:
        raise AssertionError("Validation contains a label absent from training.")
    if len(val_labels) < 2:
        raise ValueError("SupCon validation requires at least two styles in validation.")
    audit = {
        "requested_fraction": fraction,
        "actual_item_fraction": len(val) / (len(train) + len(val)),
        "actual_group_fraction": len(val_groups) / (len(train_groups) + len(val_groups)),
        "train_group_ids": sorted(train_groups),
        "val_group_ids": sorted(val_groups),
        "test_group_ids_excluded": sorted(excluded),
        "test_items_excluded": sum(len(groups[g]) for g in excluded),
        "train_only_strata": train_only_strata,
        "train_counts_by_label": dict(sorted(Counter(int(items[i]["style_idx"]) for i in train).items())),
        "val_counts_by_label": dict(sorted(Counter(int(items[i]["style_idx"]) for i in val).items())),
    }
    return train, val, audit


class DatasetView:
    """A subset that retains .items and the original style-index mapping.

    Both views share the existing motion cache; tensors are not copied. The
    supplied __getitem__ only slices and pads that cache without mutating it.
    Validation indices may contain (index, view_number) for reproducible crops
    when a small style pool needs repeated examples in a contrastive batch.
    """
    def __init__(self, base, indices, seed=None):
        self.base = base
        self.indices = tuple(indices)
        self.items = [base.items[i] for i in self.indices]
        self.seed = seed

    def __len__(self):
        return len(self.indices)

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __getitem__(self, index):
        local_index, view = index if isinstance(index, tuple) else (index, 0)
        source_index = self.indices[local_index]
        if self.seed is None:
            return self.base[source_index]
        old_state = random.getstate()
        try:
            random.seed(_seed(self.seed, self.items[local_index]["motion_id"], view))
            return self.base[source_index]
        finally:
            random.setstate(old_state)


def fixed_validation_batches(items, batch_size, samples_per_style, seed):
    """Full, balanced batches, covering every validation item at least once."""
    if batch_size % samples_per_style or samples_per_style < 2:
        raise ValueError("Validation needs batch_size divisible by samples_per_style >= 2.")
    per_batch = batch_size // samples_per_style
    if per_batch < 2:
        raise ValueError("Validation batches must have room for at least two styles.")
    pools = defaultdict(list)
    for i, item in enumerate(items):
        pools[int(item["style_idx"])].append(i)
    styles = sorted(pools)
    if len(styles) < 2:
        raise ValueError("Validation needs at least two styles for SupCon.")
    rng = random.Random(seed)
    pending = {}
    for style in styles:
        pool = pools[style][:]
        rng.shuffle(pool)
        pending[style] = [pool[i:i + samples_per_style] for i in range(0, len(pool), samples_per_style)]
    batches, visits = [], Counter()
    while any(pending.values()):
        active = [s for s in styles if pending[s]]
        rng.shuffle(active)
        chosen = active[:per_batch]
        extras = [s for s in styles if s not in chosen]
        rng.shuffle(extras)
        chosen.extend(extras[:max(0, per_batch - len(chosen))])
        while len(chosen) < per_batch:
            chosen.append(rng.choice(styles))
        batch = []
        for style in chosen:
            chunk = pending[style].pop(0) if pending[style] else []
            chunk = chunk + rng.choices(pools[style], k=samples_per_style - len(chunk))
            for i in chunk:
                batch.append((i, visits[i]))
                visits[i] += 1
        batches.append(batch)
    if set(visits) != set(range(len(items))):
        raise AssertionError("Some validation items were not covered.")
    return batches


def prepare_validation(config, dataset, sampler_class):
    """Called before calibration: it can only see the training subset."""
    from torch.utils.data import DataLoader
    import torch

    options = config.get("validation", {})
    if not options.get("enabled", False):
        sampler = sampler_class(config["sampler"], dataset)
        return dataset, sampler, DataLoader(dataset, batch_sampler=sampler), None
    if config["dataset"]["class"] != "Dataset100STYLE":
        raise ValueError("This validation integration targets Dataset100STYLE.")
    seed = int(options.get("seed", config["random_seed"]))
    fraction = float(config.get("valid_size", 0.1))
    prefixes = tuple(dataset.mirrored_motion_prefixes)
    test_ids, test_file = [], None
    if options.get("exclude_test", True):
        test_file = Path(options.get("test_split_file") or config.get("eval_style_split_file", ""))
        if not test_file.is_file():
            raise FileNotFoundError("The 100STYLE test ID list is missing: " + str(test_file))
        test_ids = [line.strip() for line in test_file.read_text().splitlines() if line.strip()]
    train_indices, val_indices, audit = grouped_split( #
        dataset.items, fraction, seed, prefixes, test_ids,
        int(options.get("min_train_groups", 1)), int(options.get("min_val_groups", 1)),
    )
    train_set = DatasetView(dataset, train_indices)
    val_set = DatasetView(dataset, val_indices, seed)
    sampler_cfg = config["sampler"]
    batch_size = int(sampler_cfg["batch_size"])
    if len(train_set) < batch_size:
        raise ValueError("The training subset is smaller than one complete training batch.")
    batches = fixed_validation_batches(
        val_set.items, batch_size, int(sampler_cfg["samples_per_style"]), seed,
    )
    serialized_items = [
        {k: item.get(k) for k in ("motion_id", "source_motion_id", "style_idx", "content_idx", "length", "mirrored")}
        for item in dataset.items
    ]
    fingerprint = hashlib.sha256(json.dumps(serialized_items, sort_keys=True).encode()).hexdigest()
    manifest = {
        "schema": 1, "seed": seed, "dataset_fingerprint": fingerprint,
        "dataset_config": config["dataset"], "sampler_config": sampler_cfg,
        "test_split_file": str(test_file) if test_file is not None else None,
        "test_ids_sha256": hashlib.sha256("\n".join(sorted(test_ids)).encode()).hexdigest(),
        "audit": audit,
        "train_motion_ids": [item["motion_id"] for item in train_set.items],
        "val_motion_ids": [item["motion_id"] for item in val_set.items],
        "fixed_val_batches": batches,
        "validation_draws": sum(map(len, batches)),
        "mean_reduction": "mean of full balanced batch losses; repeated views are included",
    }
    directory = Path(config["result_dir"]) / "validation"
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "split.json"
    serialized = json.loads(json.dumps(manifest, sort_keys=True))
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != serialized:
        raise ValueError("An incompatible split already exists. Use a new result_dir/run_name.")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    sampler = sampler_class(sampler_cfg, train_set)
    train_loader = DataLoader(train_set, batch_sampler=sampler)
    # Its private generator does not consume the training CPU RNG on iteration.
    val_loader = DataLoader(
        val_set, batch_sampler=batches, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    print(
        f"[validation] train={len(train_set)} val={len(val_set)} "
        f"val_fraction={audit['actual_item_fraction']:.1%} "
        f"excluded_test_items={audit['test_items_excluded']} batches={len(batches)}"
    )
    if audit["train_only_strata"]:
        print("[validation] Some label groups have too few recordings and remain in train; see split.json.")
    print(f"[validation] Fixed protocol saved to {manifest_path}")
    return train_set, sampler, train_loader, {
        "loader": val_loader, "seed": seed, "directory": directory,
    }


@contextmanager
def _validation_context(model, seed):
    """Restore module modes and all training RNG streams even on failure."""
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    modes = [(module, module.training) for module in model.modules()]
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.manual_seed(seed)
            model.eval()
            with torch.no_grad():
                yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for module, mode in modes:
            module.training = mode


def run_validation_epoch(model, state, compute_losses, device, epoch, writer,
                         amp_enabled=False, amp_dtype=None, train_values=None,
                         objective_names=None):
    """Compute the trainer's own loss block, without backward or optimizer calls."""
    import torch
    from tqdm import tqdm

    sums = defaultdict(lambda: [0.0, 0.0, 0.0])
    n_batches = 0
    with _validation_context(model, state["seed"]):
        for captions, motions, num_frames, style_idxs in tqdm(
            state["loader"], desc=f"Val {epoch}", leave=False,
        ):
            motions = motions.to(device)
            num_frames = num_frames.to(device)
            style_idxs = style_idxs.to(device)
            use_amp = bool(amp_enabled) and torch.device(device).type == "cuda"
            context = torch.cuda.amp.autocast(enabled=True, dtype=amp_dtype) if use_amp else nullcontext()
            with context:
                out = model(captions, motions, num_frames, style_idxs)
                losses = compute_losses(model, out, captions, motions, num_frames, style_idxs)
            for name, values in losses.items():
                if len(values) != 3:
                    raise ValueError(f"Loss {name!r} must contain (scaled, norm, raw).")
                for i, value in enumerate(values):
                    scalar = float(value.item())
                    if not math.isfinite(scalar):
                        raise FloatingPointError(f"Nonfinite validation loss: {name}, slot {i}, epoch {epoch}.")
                    sums[name][i] += scalar
            n_batches += 1
    if not n_batches:
        raise ValueError("The validation loader produced no batches.")
    means = {name: tuple(v / n_batches for v in values) for name, values in sums.items()}
    if "Total" in means:
        raise ValueError("A component named Total conflicts with the total-loss tag.")
    objective_names = tuple(means) if objective_names is None else tuple(objective_names)
    if not objective_names or not set(objective_names) <= set(means):
        raise ValueError("The optimized loss names are empty or missing from the validation result.")
    means["Total"] = tuple(sum(means[name][i] for name in objective_names) for i in range(3))
    reductions = ("Scaled", "Norm", "Raw")
    if writer is not None:
        for name, values in means.items():
            for reduction, value in zip(reductions, values):
                writer.add_scalar(f"Val/{reduction}/{name}", value, epoch)
        for name, train in (train_values or {}).items():
            if name in means:
                writer.add_scalars(
                    f"Compare/Scaled/{name}", {"train": float(train[0]), "val": means[name][0]}, epoch,
                )
        writer.flush()
    csv_path = state["directory"] / "loss_history.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as handle:
        output = csv.writer(handle)
        if new_file:
            output.writerow(["epoch", "phase", "loss", "scaled", "norm", "raw"])
        for phase, values in (("train", train_values or {}), ("val", means)):
            for name, row in sorted(values.items()):
                output.writerow([epoch, phase, name, *map(float, row)])
    total = means["Total"]
    print(f"Epoch {epoch} | Val scaled: {total[0]:.6f} | Val norm: {total[1]:.6f} | Val raw: {total[2]:.6f}")
    return means
