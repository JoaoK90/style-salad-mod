"""100STYLE clips: indexing, normalization and random training crops."""
import json
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

# Mirrored copies of a recording are stored as "M<motion_id>".
MIRROR_PREFIXES = ("M",)

# One caption per 100STYLE content type. Transitions (TR1-TR3) have none and are skipped.
CONTENT_CAPTIONS = {
    "BR": "a person is running backward",
    "BW": "a person is walking backward",
    "FR": "a person is running forward",
    "FW": "a person is walking forward",
    "ID": "a person is standing still",
    "SR": "a person is running sideways",
    "SW": "a person is walking sideways",
}
EXCLUDED_CONTENT = ("TR1", "TR2", "TR3")


@dataclass(frozen=True)
class StyleClip:
    motion_id: str
    style_idx: int
    style_name: str
    content_idx: int
    length: int
    mirrored: bool


class Dataset100STYLE(Dataset):
    """All usable 100STYLE clips, normalized and cached in RAM.

    An item is ``(caption, motion [max_frames, 263], length, style_idx)``: a random crop whose
    length is a multiple of ``unit_length`` (sometimes one unit shorter, with probability
    ``unit_double_prob``), right-padded with zeros. Crops use Python's ``random`` module.

    Config keys: motion_dir, mean_path, std_path, style_json, content_json, excluded_styles,
    unit_length, min_frames, max_frames, drop_first_frame, unit_double_prob.
    """

    def __init__(self, config):
        self.mean = np.load(config["mean_path"])
        self.std = np.load(config["std_path"])
        self.unit_length = int(config["unit_length"])
        self.max_frames = int(config["max_frames"])
        self.unit_double_prob = float(config.get("unit_double_prob", 0.0))
        self.drop_first_frame = bool(config.get("drop_first_frame", False))
        min_frames = int(config["min_frames"])

        with open(config["style_json"], "r") as f:
            motions_by_style = json.load(f)  # {style_name: [motion_ids]}
        excluded_styles = set(config.get("excluded_styles", []))
        self.style_names = [s for s in sorted(motions_by_style) if s not in excluded_styles]
        self.style_to_idx = {name: i for i, name in enumerate(self.style_names)}

        with open(config["content_json"], "r") as f:
            motions_by_content = json.load(f)  # {content_key: [motion_ids]}
        self.content_keys = sorted(motions_by_content)
        content_index = {key: i for i, key in enumerate(self.content_keys)}
        content_of = {mid: content_index[key] for key, mids in motions_by_content.items() for mid in mids}
        excluded_content = {content_index[key] for key in EXCLUDED_CONTENT if key in content_index}

        self.items = []
        self.motion_cache = {}
        counts = dict(kept=0, mirrored=0, miss=0, short=0, outlier=0, filtered=0)
        for style_name in self.style_names:
            progress = tqdm(motions_by_style[style_name], desc=f"Index 100STYLE style={style_name}", leave=False)
            for motion_id in progress:
                path = os.path.join(config["motion_dir"], f"{motion_id}.npy")
                if not os.path.exists(path):
                    counts["miss"] += 1
                    continue
                motion = np.load(path, mmap_mode="r")
                if self.drop_first_frame and motion.shape[0] > 1:
                    motion = motion[1:]
                length = int(motion.shape[0])
                if length < min_frames:
                    counts["short"] += 1
                    continue
                if np.max(np.abs((motion - self.mean) / self.std)) > 1e3:
                    counts["outlier"] += 1
                    continue
                content_idx = content_of.get(motion_id)
                if content_idx is None or content_idx in excluded_content:
                    counts["filtered"] += 1
                    continue

                normalized = np.asarray((motion - self.mean) / self.std, dtype=np.float32)
                self.motion_cache[motion_id] = torch.from_numpy(normalized.copy())
                mirrored = motion_id.startswith(MIRROR_PREFIXES)
                self.items.append(StyleClip(motion_id, self.style_to_idx[style_name], style_name,
                                            content_idx, length, mirrored))
                counts["kept"] += 1
                counts["mirrored"] += int(mirrored)
                if counts["kept"] % 200 == 0:
                    progress.set_postfix(kept=counts["kept"], mir=counts["mirrored"], miss=counts["miss"],
                                         short=counts["short"], outlier=counts["outlier"],
                                         filt=counts["filtered"])

        self.items.sort(key=lambda clip: clip.length)
        print("[100STYLE] " + " ".join(f"{k}={v}" for k, v in counts.items())
              + f" labels={len(self.style_names)}")
        print(f"[100STYLE] cached {len(self.motion_cache)} motions in RAM")

    @property
    def crop_settings(self):
        """The settings that decide what a crop looks like (saved with fixed sample selections)."""
        return {"unit_length": self.unit_length, "max_frames": self.max_frames,
                "unit_double_prob": self.unit_double_prob, "drop_first_frame": self.drop_first_frame}

    def caption(self, clip):
        return CONTENT_CAPTIONS[self.content_keys[clip.content_idx]]

    def index_of(self, motion_id):
        """Position of ``motion_id`` in ``items``."""
        for index, clip in enumerate(self.items):
            if clip.motion_id == str(motion_id):
                return index
        raise ValueError(f"motion_id={motion_id!r} not found in the 100STYLE index.")

    def centered_window(self, clip):
        """The deterministic crop used for evaluation and generation -> (motion [L, 263], start).

        L = min(clip length, max_frames), rounded down to a multiple of ``unit_length``.
        """
        motion = self.motion_cache[clip.motion_id]
        total = int(motion.shape[0])
        length = min(total, self.max_frames)
        if 0 < self.unit_length <= length:
            length -= length % self.unit_length
        start = (total - length) // 2
        return motion[start:start + length], start

    def crop_length(self, total_frames):
        """Training length for a clip of ``total_frames`` frames (may draw one ``random.random()``)."""
        unit = self.unit_length
        if unit <= 0:
            length = total_frames
        else:
            units = max(1, total_frames // unit)
            length = units * unit
            # SALAD/MLD augmentation: sometimes use one unit less.
            if unit < 10 and self.unit_double_prob > 0.0 and units > 1 and random.random() < self.unit_double_prob:
                length = (units - 1) * unit
        return max(1, min(length, self.max_frames, total_frames))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        clip = self.items[index]
        motion = self.motion_cache[clip.motion_id]
        total_frames, n_features = int(motion.shape[0]), int(motion.shape[1])
        length = self.crop_length(total_frames)
        start_max = max(0, total_frames - length)
        start = 0 if start_max == 0 else random.randint(0, start_max)
        window = motion[start:start + length]
        if length < self.max_frames:
            pad = torch.zeros(self.max_frames - length, n_features, dtype=window.dtype)
            window = torch.cat([window, pad], dim=0)
        return self.caption(clip), window, int(length), int(clip.style_idx)
