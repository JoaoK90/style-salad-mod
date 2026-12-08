"""3D t-SNE of the style embeddings of a fixed set of training clips.

The clips (round-robin over styles), their crops and the batch size are chosen once and saved
to ``tsne_fixed_samples.json``, so every epoch (and a restarted run) embeds exactly the same
clips. Outputs per epoch: ``tsne3d_epochXXX.png`` (colored by style), ``..._captions.png``
(colored by caption) and ``..._captions.csv`` (coordinates and metadata of every point).
"""
import colorsys
import csv
import hashlib
import json
import os
import random

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgb
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from style_salad.utils.random_state import evaluation_mode, isolated_rng


class FixedCropView(Dataset):
    """Clips of ``dataset`` in a fixed order, each cropped with its own saved seed."""

    def __init__(self, dataset, indices, crop_seeds):
        self.dataset = dataset
        self.indices = indices
        self.crop_seeds = crop_seeds

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        python_state, numpy_state = random.getstate(), np.random.get_state()
        try:
            random.seed(self.crop_seeds[index])
            np.random.seed(self.crop_seeds[index])
            return self.dataset[self.indices[index]]
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def select_samples(items, max_samples):
    """Up to ``max_samples`` clips, taking turns between styles in a hash-shuffled order."""
    pools = {}
    for clip in items:
        pools.setdefault(int(clip.style_idx), []).append(clip)
    for pool in pools.values():
        pool.sort(key=lambda c: (hashlib.sha256(c.motion_id.encode()).hexdigest(), c.motion_id))
    samples = []
    limit = min(int(max_samples), len(items))
    for position in range(max((len(pool) for pool in pools.values()), default=0)):
        for label in sorted(pools):
            if len(samples) >= limit:
                break
            if position < len(pools[label]):
                clip = pools[label][position]
                samples.append({
                    "motion_id": clip.motion_id,
                    "crop_seed": int.from_bytes(hashlib.sha256(clip.motion_id.encode()).digest()[:4], "little"),
                    "style_idx": int(clip.style_idx),
                    "content_idx": int(clip.content_idx),
                    "source_length": int(clip.length),
                })
        if len(samples) >= limit:
            break
    return samples


def fixed_loader(train_set, batch_size, max_samples, save_dir):
    """A DataLoader over the saved t-SNE selection (created on first use)."""
    settings = train_set.crop_settings
    index_of = {}
    for index, clip in enumerate(train_set.items):
        if clip.motion_id in index_of:
            raise ValueError(f"Duplicate motion ID in the t-SNE dataset: {clip.motion_id}")
        index_of[clip.motion_id] = index

    manifest_path = os.path.join(save_dir, "tsne_fixed_samples.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest["max_samples"] != int(max_samples):
            raise ValueError("tsne_max_samples changed. Use another result directory or remove "
                             + manifest_path + " to select a new fixed set.")
    else:
        manifest = {"schema": 1, "max_samples": int(max_samples), "batch_size": int(batch_size), **settings,
                    "samples": select_samples(train_set.items, max_samples)}

    for key, value in settings.items():
        if manifest[key] != value:
            raise ValueError(f"The saved t-SNE preprocessing changed: {key}. Use another result directory.")
    indices = []
    for sample in manifest["samples"]:
        motion_id = sample["motion_id"]
        if motion_id not in index_of or index_of[motion_id] in indices:
            raise ValueError(f"Saved t-SNE ID is missing or repeated: {motion_id}")
        clip = train_set.items[index_of[motion_id]]
        if (sample["style_idx"], sample["content_idx"], sample["source_length"]) != (
                int(clip.style_idx), int(clip.content_idx), int(clip.length)):
            raise ValueError(f"Saved t-SNE motion metadata changed: {motion_id}")
        indices.append(index_of[motion_id])
    if not os.path.exists(manifest_path):
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")

    view = FixedCropView(train_set, indices, [s["crop_seed"] for s in manifest["samples"]])
    loader = DataLoader(view, batch_size=manifest["batch_size"], shuffle=False, drop_last=False,
                        num_workers=0, generator=torch.Generator().manual_seed(42))
    print(f"[t-SNE] Using {len(view)} fixed motion IDs from {manifest_path}")
    return loader, manifest["samples"]


def collect_embeddings(model, loader, max_samples, title):
    """-> (styles [N, S], labels [N], captions, lengths); the VAE noise is seeded with 42."""
    styles, labels, captions, lengths = [], [], [], []
    collected = 0
    with tqdm(total=max_samples, desc=f"[t-SNE 3D] Extracting ({title})") as progress, \
            isolated_rng(42), evaluation_mode(model), torch.no_grad():
        for batch_captions, motions, num_frames, style_idx in loader:
            remaining = max_samples - collected
            if remaining <= 0:
                break
            style = model.encode_style(motions.to(model.device), num_frames.to(model.device))[:remaining]
            styles.append(style.cpu())
            labels.append(style_idx[:remaining])
            captions.extend(list(batch_captions)[:len(style)])
            lengths.extend(num_frames[:len(style)].tolist())
            collected += len(style)
            progress.update(len(style))
    if not styles:
        return None
    return torch.cat(styles).float().numpy(), torch.cat(labels).numpy(), captions, lengths


def plot_tsne(model, train_set, batch_size, epoch, result_dir, style_names, max_samples, writer=None,
              title="train"):
    save_dir = os.path.join(result_dir, title)
    os.makedirs(save_dir, exist_ok=True)
    loader, samples = fixed_loader(train_set, batch_size, max_samples, save_dir)
    collected = collect_embeddings(model, loader, max_samples, title)
    if collected is None:
        print("No valid samples collected for t-SNE!")
        return
    embeddings, labels, captions, lengths = collected

    print(f"[t-SNE] Running 3D t-SNE on {len(embeddings)} samples...")
    X = TSNE(n_components=3, perplexity=min(30, len(embeddings) - 1), metric="cosine",
             random_state=42).fit_transform(embeddings)

    unique_labels = np.sort(np.unique(labels))
    colors = style_colors(unique_labels, style_names)
    fig, ax = _figure_3d()
    for label in unique_labels:
        points = X[labels == label]
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], label=style_names[label], s=10, alpha=0.75,
                   color=colors[label], edgecolors="none", rasterized=True)
    _set_axes_equal(ax, X)
    handles, legend_labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, legend_labels, frameon=False, fontsize=8, markerscale=1.6, loc="upper left",
                  bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, ncol=max(1, (len(unique_labels) + 19) // 20))
    png_path = os.path.join(save_dir, f"tsne3d_epoch{epoch:03d}.png")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"[t-SNE] Saved -> {png_path}")
    if writer is not None:
        writer.add_figure(f"{title.capitalize()}/t-SNE-3D", fig, global_step=epoch)
    plt.close(fig)

    _save_caption_outputs(X, labels, captions, lengths, samples, style_names, save_dir, epoch, title, writer)


def _save_caption_outputs(X, labels, captions, lengths, samples, style_names, save_dir, epoch, title, writer):
    """Same coordinates, colored by caption, plus a CSV with every point's metadata."""
    csv_path = os.path.join(save_dir, f"tsne3d_epoch{epoch:03d}_captions.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        table = csv.writer(handle)
        table.writerow(["point_index", "tsne_x", "tsne_y", "tsne_z", "style_idx", "style_name", "caption",
                        "motion_id", "crop_seed", "num_frames"])
        for i, (point, label, caption) in enumerate(zip(X, labels, captions)):
            table.writerow([i, *point.tolist(), int(label), style_names[label], caption,
                            samples[i]["motion_id"], samples[i]["crop_seed"], lengths[i]])

    caption_array = np.asarray(captions, dtype=str)
    unique_captions = sorted(set(captions))
    fig, ax = _figure_3d()
    for caption, color in zip(unique_captions, cc.glasbey[:len(unique_captions)]):
        points = X[caption_array == caption]
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], label=caption, s=10, alpha=0.75,
                   color=to_rgb(color), edgecolors="none", rasterized=True)
    _set_axes_equal(ax, X)
    ax.legend(frameon=False, fontsize=8, markerscale=1.6, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    png_path = os.path.join(save_dir, f"tsne3d_epoch{epoch:03d}_captions.png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    if writer is not None:
        writer.add_figure(f"{title.capitalize()}/t-SNE-3D-Captions", fig, global_step=epoch)
    plt.close(fig)
    print(f"[t-SNE] Saved caption plot: {png_path}")
    print(f"[t-SNE] Saved point metadata: {csv_path}")


def style_colors(labels, style_names, sat_scale=0.85, light_shift=0.01):
    """The first K Glasbey colors, slightly softened; "Neutral" is black."""
    colors = {}
    for i, label in enumerate(labels):
        if style_names[label].lower() == "neutral":
            colors[label] = (0, 0, 0)
        else:
            h, l, s = colorsys.rgb_to_hls(*to_rgb(cc.glasbey[i]))
            colors[label] = colorsys.hls_to_rgb(h, np.clip(l + light_shift, 0.0, 1.0),
                                                np.clip(s * sat_scale, 0.0, 1.0))
    return colors


def _figure_3d():
    fig = plt.figure(figsize=(6.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("white")
    ax.grid(True)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"].update(color=(0, 0, 0, 0.25), linewidth=0.5, linestyle="-")
        axis.pane.set_facecolor((1, 1, 1, 0))
        axis.pane.set_edgecolor((0, 0, 0, 0.25))
    ax.tick_params(labelsize=8, width=0.8, length=3)
    ax.view_init(elev=18, azim=35)
    ax.set_box_aspect([1, 1, 1])
    return fig, ax


def _set_axes_equal(ax, X):
    """Equal scale on the three axes, so the grid is a cube."""
    lows, highs = X[:, :3].min(axis=0), X[:, :3].max(axis=0)
    half = max(highs - lows) / 2
    for set_limits, low, high in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lows, highs):
        middle = np.mean((low, high))
        set_limits(middle - half, middle + half)
