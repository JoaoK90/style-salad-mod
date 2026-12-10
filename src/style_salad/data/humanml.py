"""HumanML3D clips with real captions for mixed training (S1, overnight 2026-12-10).

An item is ``(caption, motion [max_frames, 263], length, reference [max_frames, 263], ref_length)``:
a random training crop and an independent random crop of the same clip used as the style
reference (self-reconstruction, as in MCM-LDM). Text segments with time tags become separate
clips, as in the HumanML3D loaders. Crops use Python's ``random`` module.

Config keys (``humanml`` section): motion_dir, text_dir, split_file, mean_path, std_path,
min_frames (40), max_frames (196), unit_length (4), batch_size (32), weight (loss weight).
"""
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

FPS = 20


class HumanML3DMixed(Dataset):
    def __init__(self, config):
        mean = np.load(config["mean_path"])
        std = np.load(config["std_path"])
        self.min_frames = int(config.get("min_frames", 40))
        self.max_frames = int(config.get("max_frames", 196))
        self.unit = int(config.get("unit_length", 4))
        with open(config["split_file"]) as f:
            ids = [line.strip() for line in f if line.strip()]
        self.motions, self.items = [], []  # items: (motion index, start, end, [captions])
        skipped = 0
        for motion_id in tqdm(ids, desc="Index HumanML3D", leave=False):
            path = os.path.join(config["motion_dir"], f"{motion_id}.npy")
            text_path = os.path.join(config["text_dir"], f"{motion_id}.txt")
            if not (os.path.exists(path) and os.path.exists(text_path)):
                skipped += 1
                continue
            motion = np.load(path)
            if len(motion) < self.min_frames or not np.isfinite(motion).all():
                skipped += 1
                continue
            full, segments = [], {}
            with open(text_path) as f:
                for line in f:
                    parts = line.strip().split("#")
                    if len(parts) < 4 or not parts[0]:
                        continue
                    begin, end = float(parts[2] or 0), float(parts[3] or 0)
                    begin, end = (0.0 if np.isnan(begin) else begin), (0.0 if np.isnan(end) else end)
                    if begin == 0.0 and end == 0.0:
                        full.append(parts[0])
                    else:
                        segments.setdefault((int(begin * FPS), int(end * FPS)), []).append(parts[0])
            index = len(self.motions)
            self.motions.append(torch.from_numpy(((motion - mean) / std).astype(np.float32)))
            if full:
                self.items.append((index, 0, len(motion), full))
            for (a, b), caps in segments.items():
                if b - a >= self.min_frames and b <= len(motion):
                    self.items.append((index, a, b, caps))
        print(f"[HumanML3D] clips={len(self.items)} motions={len(self.motions)} skipped={skipped}")

    def __len__(self):
        return len(self.items)

    def _crop(self, motion, length):
        start = random.randint(0, len(motion) - length)
        window = motion[start:start + length]
        if length < self.max_frames:
            window = torch.cat([window, torch.zeros(self.max_frames - length, motion.shape[1])], dim=0)
        return window

    def _units(self, frames):
        return max(self.unit, frames - frames % self.unit)

    def __getitem__(self, i):
        index, a, b, captions = self.items[i]
        motion = self.motions[index][a:b]
        total = len(motion)
        length = self._units(min(total, self.max_frames))
        # Reference: another random window of the same clip (between half and all of it).
        high = min(total, self.max_frames)
        low = min(max(self.min_frames, total // 2), high)
        ref_length = self._units(random.randint(low, high))
        return (random.choice(captions), self._crop(motion, length), length,
                self._crop(motion, ref_length), ref_length)


def humanml_batches(config, device):
    """Endless iterator of device batches ``(captions, motion, lengths, ref, ref_lengths, null)``;
    the second half of every batch gets the null style (prior preservation)."""
    dataset = HumanML3DMixed(config)
    loader = torch.utils.data.DataLoader(dataset, batch_size=int(config.get("batch_size", 32)),
                                         shuffle=True, drop_last=True, num_workers=0)
    while True:
        for captions, motion, lengths, ref, ref_lengths in loader:
            n = len(captions)
            null = torch.arange(n, device=device) >= n // 2
            yield (list(captions), motion.to(device), lengths.to(device), ref.to(device),
                   ref_lengths.to(device), null)
