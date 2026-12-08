"""The style-transfer test set of SMooDi: HumanML3D content x 100STYLE style references.

Adapted from SMooDi (https://github.com/neu-vi/SMooDi), mld/data/humanml/data/dataset.py.
Each item pairs HumanML3D test motion ``index`` and one of its captions (the content) with a
random 100STYLE test clip (the style reference); both are randomly cropped to a multiple of
4 frames. The random choices use Python's ``random`` and NumPy, which the DataLoader seeds
per worker.
"""
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

MIN_FRAMES, MAX_FRAMES = 40, 200  # clips must have MIN_FRAMES <= frames < MAX_FRAMES
MAX_TEXT_TOKENS = 20
UNIT_LENGTH = 4
SEGMENT_PREFIXES = "ABCDEFGHIJKLMNOPQRSTUVW"


@dataclass
class TestClip:
    motion: np.ndarray  # [frames, 263], not normalized
    captions: list      # HumanML3D: (caption, tokens) pairs; 100STYLE: caption strings
    label: int = -1     # 100STYLE only: classifier label of the style


@dataclass
class TestBatch:
    captions: list               # HumanML3D captions, sorted by decreasing token count
    motions: torch.Tensor        # [B, F, 263] content motions (zero-padded, 100STYLE normalization)
    lengths: list
    word_embs: torch.Tensor      # [B, 22, 300] GloVe tokens of the captions, for the T2M text encoder
    pos_ohot: torch.Tensor       # [B, 22, 15]
    text_lengths: torch.Tensor   # [B]
    references: torch.Tensor     # [B, F_ref, 263] style references (zero-padded, 100STYLE normalization)
    reference_lengths: list
    labels: torch.Tensor         # [B] classifier labels of the reference styles


class StyleTransferTestSet(Dataset):
    """Config paths: HumanML3D motions/texts and test ids; 100STYLE motions/texts and test ids.
    ``mean``/``std`` (100STYLE statistics) normalize both motions."""

    def __init__(self, mean, std, word_vectorizer, labels, humanml_motion_dir, humanml_text_dir,
                 humanml_ids_file, style_motion_dir, style_text_dir, style_ids_file):
        self.mean, self.std = mean, std
        self.word_vectorizer = word_vectorizer
        self.content, self.content_names = self._load_humanml(humanml_ids_file, humanml_motion_dir,
                                                              humanml_text_dir)
        self.references, self.reference_names = self._load_100style(style_ids_file, style_motion_dir,
                                                                     style_text_dir, labels)

    @staticmethod
    def _load_humanml(ids_file, motion_dir, text_dir):
        """Whole motions plus every captioned segment (a separate clip named "<letter>_<id>")."""
        clips, names = {}, []
        for name in tqdm(_read_ids(ids_file), desc="Loading HumanML3D test set"):
            motion = np.load(os.path.join(motion_dir, name + ".npy"))
            if not MIN_FRAMES <= len(motion) < MAX_FRAMES:
                continue
            captions, has_whole_motion_caption = [], False
            with open(os.path.join(text_dir, name + ".txt")) as handle:
                for line in handle.readlines():
                    fields = line.strip().split("#")
                    entry = (fields[0], fields[1].split(" "))
                    start, end = float(fields[2]), float(fields[3])
                    start, end = (0.0 if np.isnan(start) else start), (0.0 if np.isnan(end) else end)
                    captions.append(entry)
                    if start == 0.0 and end == 0.0:
                        has_whole_motion_caption = True
                        captions.append(entry)  # as in SMooDi: whole-motion captions are listed twice
                        continue
                    try:
                        segment = motion[int(start * 20):int(end * 20)]
                    except OverflowError:
                        print(fields, start, end, name)
                        continue
                    if not MIN_FRAMES <= len(segment) < MAX_FRAMES:
                        continue
                    segment_name = random.choice(SEGMENT_PREFIXES) + "_" + name
                    while segment_name in clips:
                        segment_name = random.choice(SEGMENT_PREFIXES) + "_" + name
                    clips[segment_name] = TestClip(segment, [entry])
                    names.append(segment_name)
            if has_whole_motion_caption:
                clips[name] = TestClip(motion, captions)
                names.append(name)
        return clips, sorted(names, key=lambda n: len(clips[n].motion))

    @staticmethod
    def _load_100style(ids_file, motion_dir, text_dir, labels):
        """Note: an id listed twice in the file (the 100STYLE test list has one) is drawn twice as often."""
        clips, names = {}, []
        for name in tqdm(_read_ids(ids_file), desc="Loading 100STYLE test set"):
            motion = np.load(os.path.join(motion_dir, name + ".npy"))
            label = labels.label[name]
            if not MIN_FRAMES <= len(motion) < MAX_FRAMES:
                continue
            with open(os.path.join(text_dir, name + ".txt")) as handle:
                captions = [line.strip().split("#")[0] for line in handle.readlines()]
            clips[name] = TestClip(motion, captions, label)
            names.append(name)
        return clips, sorted(names, key=lambda n: len(clips[n].motion))

    def __len__(self):
        return len(self.content_names)

    def __getitem__(self, index):
        content = self.content[self.content_names[index]]
        shift = random.randint(0, len(self.reference_names) - 1)
        reference = self.references[self.reference_names[(index + shift) % len(self.reference_names)]]
        caption, tokens = random.choice(content.captions)
        random.choice(reference.captions)  # unused draw, kept for reproducibility of the random stream

        if len(tokens) < MAX_TEXT_TOKENS:
            tokens = ["sos/OTHER"] + tokens + ["eos/OTHER"]
            text_length = len(tokens)
            tokens = tokens + ["unk/OTHER"] * (MAX_TEXT_TOKENS + 2 - text_length)
        else:
            tokens = ["sos/OTHER"] + tokens[:MAX_TEXT_TOKENS] + ["eos/OTHER"]
            text_length = len(tokens)
        vectors = [self.word_vectorizer[token] for token in tokens]
        word_embs = np.concatenate([word[None, :] for word, _ in vectors], axis=0)
        pos_ohot = np.concatenate([pos[None, :] for _, pos in vectors], axis=0)

        # Crop both clips to a multiple of 4 frames; one time in three, 4 frames shorter.
        units_less = 1 if np.random.choice(["single", "single", "double"]) == "double" else 0
        content_motion, content_length = self._random_crop(content.motion, units_less)
        reference_motion, reference_length = self._random_crop(reference.motion, units_less)
        if np.any(np.isnan(content_motion)):
            raise ValueError("nan in motion")
        return (word_embs, pos_ohot, caption, text_length, content_motion, content_length,
                reference_motion, reference_length, reference.label)

    def _random_crop(self, motion, units_less):
        length = (len(motion) // UNIT_LENGTH - units_less) * UNIT_LENGTH
        start = random.randint(0, len(motion) - length)
        return (motion[start:start + length] - self.mean) / self.std, length


def _read_ids(path):
    with open(path) as handle:
        return [line.strip() for line in handle.readlines()]


def collate(items):
    """Sort by decreasing caption token count (the T2M text encoder needs it) and pad."""
    items = sorted(items, key=lambda item: item[3], reverse=True)
    (word_embs, pos_ohot, captions, text_lengths, motions, lengths,
     references, reference_lengths, labels) = zip(*items)
    return TestBatch(
        captions=list(captions),
        motions=pad_stack(motions),
        lengths=list(lengths),
        word_embs=pad_stack(word_embs),
        pos_ohot=pad_stack(pos_ohot),
        text_lengths=torch.tensor(text_lengths),
        references=pad_stack(references),
        reference_lengths=list(reference_lengths),
        labels=torch.tensor(labels),
    )


def pad_stack(arrays):
    """2D arrays of different lengths -> zero-padded float32 tensor [B, max length, D]."""
    tensors = [torch.tensor(array).float() for array in arrays]
    batch = tensors[0].new_zeros((len(tensors), max(len(t) for t in tensors), tensors[0].shape[1]))
    for row, tensor in zip(batch, tensors):
        row[:len(tensor)] += tensor
    return batch
