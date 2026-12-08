"""The pretrained networks that score generated motions.

* ``StyleClassifier``: the SMooDi 100STYLE style classifier, for the style recognition
  accuracy (SRA). Architecture from SMooDi (https://github.com/neu-vi/SMooDi), reduced to its
  classification path; parameter names match the released checkpoint.
* ``StyleLabels``: the classifier's label file.
* The T2M text/motion evaluators of HumanML3D (loaded through SALAD), for FID, R-precision
  and matching scores.
* ``FeatureNormalization``: each network expects features normalized with its own statistics.
"""
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from salad.models.t2m_eval_wrapper import build_evaluators

# Defaults of the evaluation config keys.
CLASSIFIER_PATH = "checkpoints/style_classifier/style_classifier.pt"  # style_classifier_path
LABELS_PATH = "dataset/100style/100STYLE_name_dict_Filter.txt"        # style_name_dict_path
STATS_PATHS = {  # <kind>_mean_path, <kind>_std_path
    "style": ("dataset/100style/Mean.npy", "dataset/100style/Std.npy"),  # 100STYLE: the classifier's
    "eval": ("checkpoints/t2m/Comp_v6_KLD01/meta/mean.npy",              # HumanML3D: the T2M evaluators'
             "checkpoints/t2m/Comp_v6_KLD01/meta/std.npy"),
}


class StyleLabels:
    """The classifier's label file: one ``<motion_id> <Style>_<content>_<take>.bvh <label>`` line per clip."""

    def __init__(self, path, nclasses):
        self.label = {}  # motion id -> classifier label
        self.style = {}  # motion id -> style name
        for line in Path(path).read_text().splitlines():
            fields = line.split()
            if len(fields) < 3:
                continue
            motion_id, label = fields[0], int(fields[2])
            if not 0 <= label < nclasses:
                raise ValueError(f"Classifier label outside [0, {nclasses}): {line}")
            if self.label.get(motion_id, label) != label:
                raise ValueError(f"Conflicting classifier labels for {motion_id}")
            self.label[motion_id] = label
            self.style[motion_id] = fields[1].split("_")[0]
        self.style_of_label = {label: self.style[motion_id] for motion_id, label in self.label.items()}

    def label_of_style(self):
        """Style name -> label (an error if a style name has two labels)."""
        labels = {}
        for motion_id, label in self.label.items():
            style = self.style[motion_id]
            if labels.setdefault(style, label) != label:
                raise ValueError(f"Ambiguous classifier label for {style}")
        return labels


class FeatureNormalization:
    """Mean/std of the 263 motion features: normalized <-> physical features."""

    def __init__(self, mean_path, std_path, device):
        mean, std = np.load(mean_path).reshape(-1), np.load(std_path).reshape(-1)
        if (mean.shape != (263,) or std.shape != (263,) or not np.isfinite(mean).all()
                or not np.isfinite(std).all() or np.any(std <= 0)):
            raise ValueError(f"Invalid normalization statistics: {mean_path}, {std_path}")
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=device)

    def to_physical(self, features):
        return features * self.std + self.mean

    def normalize(self, physical):
        return (physical - self.mean) / self.std


def renormalize(features, source, target):
    """Features normalized with ``source`` -> the same features normalized with ``target``."""
    return target.normalize(source.to_physical(features))


class LearnedPositionEmbedding(nn.Module):
    """Sequence-first learned position embedding: x [L, B, D] -> x + pe[:L]."""

    def __init__(self, d_model, max_len=500):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(max_len, 1, d_model))
        nn.init.uniform_(self.pe)

    def forward(self, x):
        return x + self.pe[:x.shape[0], :]


class EncoderLayer(nn.Module):
    """Post-norm transformer encoder layer (sequence-first)."""

    def __init__(self, d_model, n_heads, ff_size, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.linear1 = nn.Linear(d_model, ff_size)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ff_size, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask):
        attended = self.self_attn(x, x, value=x, key_padding_mask=key_padding_mask)[0]
        x = self.norm1(x + self.dropout1(attended))
        out = self.linear2(self.dropout(F.gelu(self.linear1(x))))
        return self.norm2(x + self.dropout2(out))


class Encoder(nn.Module):
    def __init__(self, layer, num_layers, norm):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.norm = norm

    def forward(self, x, key_padding_mask):
        for layer in self.layers:
            x = layer(x, key_padding_mask)
        return self.norm(x)


class StyleClassifier(nn.Module):
    """Motion features [B, F, 263] (100STYLE normalization) -> style logits [B, nclasses].

    Two learned tokens are prepended to the frame embeddings; the first one's encoding is
    classified. The construction order is kept: it fixes the random numbers consumed.
    """

    def __init__(self, nclasses, latent_dim=256, ff_size=1024, num_layers=6, num_heads=4, dropout=0.1):
        super().__init__()
        self.skel_embedding = nn.Linear(263, latent_dim)
        self.global_motion_token = nn.Parameter(torch.randn(2, latent_dim))
        self.query_pos = LearnedPositionEmbedding(latent_dim)
        self.mem_pos = LearnedPositionEmbedding(latent_dim)  # unused; part of the checkpoint
        layer = EncoderLayer(latent_dim, num_heads, ff_size, dropout)
        self.encoder = Encoder(layer, num_layers, nn.LayerNorm(latent_dim))
        # Unused convolutional head; part of the checkpoint.
        self.classification_layers = nn.Sequential(nn.ReplicationPad1d((2, 2)),
                                                   nn.Conv1d(latent_dim, nclasses, kernel_size=5))
        self.classifier = nn.Linear(latent_dim, nclasses)

    def forward(self, features, lengths=None):
        """Without ``lengths`` every frame, padding included, is attended to."""
        batch_size, num_frames, _ = features.shape
        device = features.device
        lengths = torch.tensor([num_frames] * batch_size if lengths is None else lengths, device=device)
        valid = torch.arange(max(lengths), device=device).expand(batch_size, -1) < lengths[:, None]
        frames = self.skel_embedding(features.float()).permute(1, 0, 2)  # [F, B, D]
        tokens = torch.tile(self.global_motion_token[:, None, :], (1, batch_size, 1))  # [2, B, D]
        token_valid = torch.ones((batch_size, tokens.shape[0]), dtype=torch.bool, device=device)
        sequence = self.query_pos(torch.cat((tokens, frames), dim=0))
        encoded = self.encoder(sequence, key_padding_mask=~torch.cat((token_valid, valid), dim=1))
        return self.classifier(encoded[0])


def load_style_classifier(path, nclasses, device):
    """The pretrained style classifier, frozen and in eval mode."""
    classifier = StyleClassifier(nclasses).to(device)
    classifier.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return classifier.eval().requires_grad_(False)


def configured_classifier(config, device):
    """-> (style classifier, its labels), from the ``style_classifier_*`` and ``style_name_dict_path`` keys."""
    nclasses = int(config.get("style_classifier_nclasses", 47))
    classifier = load_style_classifier(config.get("style_classifier_path", CLASSIFIER_PATH), nclasses, device)
    return classifier, StyleLabels(config.get("style_name_dict_path", LABELS_PATH), nclasses)


def stats_paths(config, kind):
    """The configured ``<kind>_mean_path`` and ``<kind>_std_path``; ``kind`` is "style" or "eval"."""
    mean_path, std_path = STATS_PATHS[kind]
    return config.get(f"{kind}_mean_path", mean_path), config.get(f"{kind}_std_path", std_path)


def configured_normalization(config, kind, device):
    return FeatureNormalization(*stats_paths(config, kind), device)


def load_t2m_evaluators(device, checkpoints_dir="./checkpoints"):
    """The frozen HumanML3D evaluators -> (text_encoder, motion_encoder, movement_encoder)."""
    networks = build_evaluators({
        "dataset_name": "t2m", "device": device,
        "dim_word": 300, "dim_pos_ohot": 15, "dim_motion_hidden": 1024,
        "dim_text_hidden": 512, "dim_coemb_hidden": 512, "dim_pose": 263,
        "dim_movement_enc_hidden": 512, "dim_movement_latent": 512,
        "checkpoints_dir": checkpoints_dir, "unit_length": 4,
    })
    for network in networks:
        network.to(device).eval().requires_grad_(False)
    return networks


def motion_embeddings(motion_encoder, movement_encoder, features, lengths):
    """T2M motion embeddings [B, 512] (numpy), in order of DECREASING length.

    ``features`` [B, F, 263] must be in the evaluators' normalization.
    """
    order = torch.argsort(lengths, descending=True)
    movement = movement_encoder(features[order, ..., :-4])
    return motion_encoder(movement, lengths[order] // 4).flatten(1).float().cpu().numpy()
