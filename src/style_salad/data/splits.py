"""Leak-free train/validation split of 100STYLE and fixed, balanced validation batches.

Everything here is deterministic: random choices use private ``random.Random`` generators
seeded from SHA-256 digests, so the split never depends on (or disturbs) the global RNGs.
"""
import hashlib
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from torch.utils.data import Dataset

from style_salad.data.style100 import MIRROR_PREFIXES


def stable_seed(*parts):
    """A 32-bit seed derived from ``parts``, identical on every machine and Python version."""
    value = "\0".join(map(str, parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") % (2**32)


def recording_id(motion_id, prefixes=MIRROR_PREFIXES):
    """The original recording of a clip: "M030001" (mirrored copy) -> "030001"."""
    motion_id = Path(str(motion_id)).stem
    for prefix in sorted(prefixes, key=len, reverse=True):
        if prefix and motion_id.startswith(prefix) and len(motion_id) > len(prefix):
            return motion_id[len(prefix):]
    return motion_id


def grouped_split(items, fraction, seed, test_ids=(), min_train_groups=1, min_val_groups=1):
    """Split clips into train/validation indices without separating copies of one recording.

    Recordings listed in ``test_ids`` are dropped. Recordings are stratified by the set of style
    labels their clips carry, and about ``fraction`` of each stratum goes to validation.
    Returns ``(train_indices, val_indices, audit)``.
    """
    if not 0 < fraction < 1:
        raise ValueError("valid_size must be strictly between 0 and 1.")
    if min_train_groups < 1 or min_val_groups < 1:
        raise ValueError("Both minimum group counts must be at least 1.")
    groups = defaultdict(list)
    for i, clip in enumerate(items):
        groups[recording_id(clip.motion_id)].append(i)
    test_groups = {recording_id(motion_id) for motion_id in test_ids}
    excluded = {group for group in groups if group in test_groups}

    strata = defaultdict(list)
    for group, indices in groups.items():
        if group not in excluded:
            labels = tuple(sorted({int(items[i].style_idx) for i in indices}))
            strata[labels].append(group)
    train_groups, val_groups = set(), set()
    train_only_strata = []
    for labels, pool in sorted(strata.items()):
        pool = sorted(pool)
        random.Random(stable_seed(seed, labels)).shuffle(pool)
        if len(pool) < min_train_groups + min_val_groups:
            train_groups.update(pool)
            train_only_strata.append({"labels": list(labels), "groups": len(pool)})
            continue
        n_val = max(min_val_groups, int(math.floor(len(pool) * fraction + 0.5)))
        n_val = min(n_val, len(pool) - min_train_groups)
        val_groups.update(pool[:n_val])
        train_groups.update(pool[n_val:])

    train = sorted(i for group in train_groups for i in groups[group])
    val = sorted(i for group in val_groups for i in groups[group])
    if not train or not val:
        raise ValueError("Cannot create nonempty train/val sets after filtering test IDs. "
                         "Inspect the audit and the number of independent recordings per style.")
    train_labels = {int(items[i].style_idx) for i in train}
    val_labels = {int(items[i].style_idx) for i in val}
    if not val_labels <= train_labels:
        raise AssertionError("Validation contains a label absent from training.")
    if len(val_labels) < 2:
        raise ValueError("SupCon validation requires at least two styles in validation.")

    def counts_by_label(indices):
        return dict(sorted(Counter(int(items[i].style_idx) for i in indices).items()))

    audit = {
        "requested_fraction": fraction,
        "actual_item_fraction": len(val) / (len(train) + len(val)),
        "actual_group_fraction": len(val_groups) / (len(train_groups) + len(val_groups)),
        "train_group_ids": sorted(train_groups),
        "val_group_ids": sorted(val_groups),
        "test_group_ids_excluded": sorted(excluded),
        "test_items_excluded": sum(len(groups[g]) for g in excluded),
        "train_only_strata": train_only_strata,
        "train_counts_by_label": counts_by_label(train),
        "val_counts_by_label": counts_by_label(val),
    }
    return train, val, audit


class ClipSubset(Dataset):
    """Some clips of a Dataset100STYLE (sharing its motion cache).

    With ``crop_seed`` set, an index may be an ``(index, view)`` pair and every pair always gets
    the same random crop; the global Python RNG state is restored afterwards.
    """

    def __init__(self, base, indices, crop_seed=None):
        self.base = base
        self.indices = tuple(indices)
        self.items = [base.items[i] for i in self.indices]
        self.crop_seed = crop_seed
        self.crop_settings = base.crop_settings

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        local_index, view = index if isinstance(index, tuple) else (index, 0)
        source_index = self.indices[local_index]
        if self.crop_seed is None:
            return self.base[source_index]
        saved = random.getstate()
        try:
            random.seed(stable_seed(self.crop_seed, self.items[local_index].motion_id, view))
            return self.base[source_index]
        finally:
            random.setstate(saved)


def fixed_validation_batches(items, batch_size, samples_per_style, seed):
    """Full, style-balanced batches of ``(index, view)`` pairs covering every item at least once.

    Small styles are topped up with repeated clips; each repetition gets a new ``view`` number,
    hence a different (but fixed) crop.
    """
    if batch_size % samples_per_style or samples_per_style < 2:
        raise ValueError("Validation needs batch_size divisible by samples_per_style >= 2.")
    styles_per_batch = batch_size // samples_per_style
    if styles_per_batch < 2:
        raise ValueError("Validation batches must have room for at least two styles.")
    pools = defaultdict(list)
    for i, clip in enumerate(items):
        pools[int(clip.style_idx)].append(i)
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
        chosen = active[:styles_per_batch]
        extras = [s for s in styles if s not in chosen]
        rng.shuffle(extras)
        chosen.extend(extras[:max(0, styles_per_batch - len(chosen))])
        while len(chosen) < styles_per_batch:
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
