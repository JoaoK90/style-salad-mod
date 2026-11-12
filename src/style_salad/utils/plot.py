
import os
import csv  # #TSNE: Export each point with its style label and original caption.
import colorsys
import hashlib  # #TSNE: Derive a stable crop seed from each motion ID.
import json  # #TSNE: Reuse the saved motion selection across epochs and restarts.
import random  # #TSNE: Fix dataset crops without consuming the training RNG.

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader  # #TSNE: Bypass the random training sampler.
from matplotlib.colors import to_rgb
from sklearn.manifold import TSNE
from tqdm import tqdm


def soften_rgb(rgb, sat_scale=0.85, light_shift=0.01):
    """
    Gentle softening for Glasbey:
      - sat_scale < 1 reduces neon slightly
      - light_shift > 0 lifts very dark colors a touch
    """
    r, g, b = rgb
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    s = np.clip(s * sat_scale, 0.0, 1.0)
    l = np.clip(l + light_shift, 0.0, 1.0)
    return colorsys.hls_to_rgb(h, l, s)


def style_3d_axes(ax):
    ax.set_facecolor("white")
    ax.grid(True)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis._axinfo["grid"]["color"] = (0, 0, 0, 0.25)
        axis._axinfo["grid"]["linewidth"] = 0.5
        axis._axinfo["grid"]["linestyle"] = "-"

    # Transparent panes
    try:
        ax.xaxis.pane.set_facecolor((1, 1, 1, 0))
        ax.yaxis.pane.set_facecolor((1, 1, 1, 0))
        ax.zaxis.pane.set_facecolor((1, 1, 1, 0))

        ax.xaxis.pane.set_edgecolor((0, 0, 0, 0.25))
        ax.yaxis.pane.set_edgecolor((0, 0, 0, 0.25))
        ax.zaxis.pane.set_edgecolor((0, 0, 0, 0.25))
    except Exception:
        pass

    ax.tick_params(labelsize=8, width=0.8, length=3)


def make_style_colors_glasbey_first_k(unique_labels, label_to_name_dict=None,
                                     neutral_name="neutral",
                                     sat_scale=0.85, light_shift=0.01):
    """
    Matches your previous behavior: pick the first K colors from cc.glasbey,
    but optionally soften them.

    For 25 fixed styles, this will be consistent across runs as long as labels are consistent.
    """
    K = len(unique_labels)

    # First K from glasbey (old behavior)
    base = [to_rgb(c) for c in cc.glasbey[:K]]

    # Soften (optional)
    base = [soften_rgb(c, sat_scale=sat_scale, light_shift=light_shift) for c in base]

    style_colors = {}
    for i, label in enumerate(unique_labels):
        name = (label_to_name_dict.get(label, str(label)) if label_to_name_dict else str(label)).lower()
        if name == neutral_name:
            style_colors[label] = (0, 0, 0)
        else:
            style_colors[label] = base[i]

    return style_colors

def set_axes_equal(ax, X):
    """
    Make 3D axes have equal scale so the grid looks like a cube.
    """
    x_limits = (X[:, 0].min(), X[:, 0].max())
    y_limits = (X[:, 1].min(), X[:, 1].max())
    z_limits = (X[:, 2].min(), X[:, 2].max())

    x_range = x_limits[1] - x_limits[0]
    y_range = y_limits[1] - y_limits[0]
    z_range = z_limits[1] - z_limits[0]

    max_range = max(x_range, y_range, z_range)

    x_mid = np.mean(x_limits)
    y_mid = np.mean(y_limits)
    z_mid = np.mean(z_limits)

    ax.set_xlim(x_mid - max_range / 2, x_mid + max_range / 2)
    ax.set_ylim(y_mid - max_range / 2, y_mid + max_range / 2)
    ax.set_zlim(z_mid - max_range / 2, z_mid + max_range / 2)


# #TSNE: Repeat the original dataset preprocessing with a saved seed per motion.
class _FixedTSNEView:
    def __init__(self, dataset, indices, samples):
        self.dataset = dataset
        self.indices = indices
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            seed = self.samples[index]["crop_seed"]
            random.seed(seed)
            np.random.seed(seed)
            return self.dataset[self.indices[index]]
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


# #TSNE: Select unique motion IDs once, then load that same ordered selection.
def _fixed_tsne_loader(loader, max_samples, save_dir):
    dataset = loader.dataset
    items_by_id = {}
    for index, item in enumerate(dataset.items):
        motion_id = str(item["motion_id"])
        if motion_id in items_by_id:
            raise ValueError(f"Duplicate motion ID in the t-SNE dataset: {motion_id}")
        items_by_id[motion_id] = index

    manifest_path = os.path.join(save_dir, "tsne_fixed_samples.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest["max_samples"] != int(max_samples):
            raise ValueError(
                "tsne_max_samples changed. Use another result directory or remove "
                + manifest_path + " to select a new fixed set."
            )
    else:
        # #TSNE: Take turns between styles; hash order avoids selecting only the first IDs.
        pools = {}
        for motion_id, index in items_by_id.items():
            label = int(dataset.items[index]["style_idx"])
            pools.setdefault(label, []).append(motion_id)
        for pool in pools.values():
            pool.sort(key=lambda motion_id: (hashlib.sha256(motion_id.encode()).hexdigest(), motion_id))

        samples = []
        limit = min(int(max_samples), len(items_by_id))
        for position in range(max((len(pool) for pool in pools.values()), default=0)):
            for label in sorted(pools):
                if len(samples) >= limit:
                    break
                if position < len(pools[label]):
                    motion_id = pools[label][position]
                    item = dataset.items[items_by_id[motion_id]]
                    crop_seed = int.from_bytes(hashlib.sha256(motion_id.encode()).digest()[:4], "little")
                    samples.append({
                        "motion_id": motion_id,
                        "crop_seed": crop_seed,
                        "style_idx": int(item["style_idx"]),
                        "content_idx": int(item["content_idx"]),
                        "source_length": int(item["length"]),
                    })
            if len(samples) >= limit:
                break
        batch_size = getattr(loader.batch_sampler, "batch_size", None) or loader.batch_size or 64
        manifest = {
            "schema": 1,
            "max_samples": int(max_samples),
            "batch_size": int(batch_size),
            "unit_length": int(dataset.unit_length),
            "max_frames": dataset.max_frames,
            "unit_double_prob": float(dataset.unit_double_prob),
            "drop_first_frame": bool(dataset.drop_first_frame),
            "samples": samples,
        }

    # #TSNE: Never silently replace missing IDs or change the saved crop protocol.
    for key in ("unit_length", "max_frames", "unit_double_prob", "drop_first_frame"):
        if manifest[key] != getattr(dataset, key):
            raise ValueError(f"The saved t-SNE preprocessing changed: {key}. Use another result directory.")
    indices = []
    seen_ids = set()
    for sample in manifest["samples"]:
        motion_id = sample["motion_id"]
        if motion_id in seen_ids or motion_id not in items_by_id:
            raise ValueError(f"Saved t-SNE ID is missing or repeated: {motion_id}")
        seen_ids.add(motion_id)
        index = items_by_id[motion_id]
        item = dataset.items[index]
        if (sample["style_idx"], sample["content_idx"], sample["source_length"]) != (
            int(item["style_idx"]), int(item["content_idx"]), int(item["length"])
        ):
            raise ValueError(f"Saved t-SNE motion metadata changed: {motion_id}")
        indices.append(index)
    if not os.path.exists(manifest_path):
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")

    view = _FixedTSNEView(dataset, indices, manifest["samples"])
    fixed_loader = DataLoader(
        view, batch_size=manifest["batch_size"], shuffle=False, drop_last=False,
        num_workers=0, generator=torch.Generator().manual_seed(42),
    )
    print(f"[t-SNE] Using {len(view)} fixed motion IDs from {manifest_path}")
    return fixed_loader, manifest["samples"]


# #TSNE: Keep captions aligned with embeddings and restore every module's mode.
def _collect_tsne_samples(model, loader, max_samples, title, dimensions):
    all_embeddings, all_labels, all_captions, all_lengths = [], [], [], []
    module_modes = [(module, module.training) for module in model.modules()]
    collected = 0
    pbar = tqdm(total=max_samples, desc=f"[t-SNE {dimensions}D] Extracting ({title})")
    try:
        model.eval()
        # #TSNE: Repeat any VAE sampling while leaving the training Torch RNG unchanged.
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(42)
            with torch.no_grad():
                for batch in loader:
                    remaining = max_samples - collected
                    if remaining <= 0:
                        break
                    style, style_idx = model.style(batch)
                    style = style[:remaining]
                    style_idx = style_idx[:remaining]
                    captions = list(batch[0])[:len(style)]
                    if len(captions) != len(style) or len(style_idx) != len(style):
                        raise ValueError("t-SNE embeddings, labels and captions must have matching lengths.")
                    all_embeddings.append(style.detach().cpu())
                    all_labels.append(style_idx.detach().cpu())
                    all_captions.extend(captions)
                    all_lengths.extend(batch[2][:len(style)].tolist())
                    collected += len(style)
                    pbar.update(len(style))
    finally:
        pbar.close()
        # #TSNE: Preserve mixed modes, including any frozen modules already in eval mode.
        for module, was_training in module_modes:
            module.training = was_training

    if not all_labels:
        print("No valid samples collected for t-SNE!")
        return None
    embeddings_np = torch.cat(all_embeddings).float().numpy()
    labels_np = torch.cat(all_labels).numpy()
    return embeddings_np, labels_np, all_captions, all_lengths


# #TSNE: Export existing coordinates; the caption plot never fits another t-SNE.
def _save_caption_outputs(X, labels, captions, save_dir, epoch, title,
                          label_to_name_dict, writer, dimensions, dpi=300,
                          sample_metadata=None, lengths=None):
    csv_path = os.path.join(save_dir, f"tsne{dimensions}d_epoch{epoch:03d}_captions.csv")
    coordinate_names = ["tsne_x", "tsne_y", "tsne_z"][:dimensions]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        table = csv.writer(handle)
        table.writerow(["point_index", *coordinate_names, "style_idx", "style_name", "caption",
                        "motion_id", "crop_seed", "num_frames"])
        for i, (point, label, caption) in enumerate(zip(X, labels, captions)):
            name = label_to_name_dict.get(label, str(label)) if label_to_name_dict else str(label)
            # #TSNE: Record the persistent ID and crop seed beside every plotted point.
            metadata = sample_metadata[i] if sample_metadata is not None else {}
            length = lengths[i] if lengths is not None else ""
            table.writerow([i, *point.tolist(), int(label), name, caption,
                            metadata.get("motion_id", ""), metadata.get("crop_seed", ""), length])

    caption_array = np.asarray(captions, dtype=str)
    unique_captions = sorted(set(captions))
    caption_colors = [to_rgb(color) for color in cc.glasbey[:len(unique_captions)]]
    fig = plt.figure(figsize=(6.0, 6.0))
    if dimensions == 3:
        ax = fig.add_subplot(111, projection="3d")
        style_3d_axes(ax)
        ax.view_init(elev=18, azim=35)
        ax.set_box_aspect([1, 1, 1])
        set_axes_equal(ax, X)
    else:
        ax = fig.add_subplot(111)
        ax.set_facecolor("white")
        ax.grid(True, linewidth=0.5, color=(0, 0, 0, 0.25))
        ax.set_xticks([])
        ax.set_yticks([])
    for caption, color in zip(unique_captions, caption_colors):
        points = X[caption_array == caption]
        coordinates = [points[:, axis] for axis in range(dimensions)]
        ax.scatter(*coordinates, label=caption, s=10, alpha=0.75,
                   color=color, edgecolors="none", rasterized=True)
    ax.legend(frameon=False, fontsize=8, markerscale=1.6,
              loc="upper left", bbox_to_anchor=(1.02, 1.0))
    png_path = os.path.join(save_dir, f"tsne{dimensions}d_epoch{epoch:03d}_captions.png")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    if writer is not None:
        writer.add_figure(f"{title.capitalize()}/t-SNE-{dimensions}D-Captions",
                          fig, global_step=epoch)
    plt.close(fig)
    print(f"[t-SNE] Saved caption plot: {png_path}")
    print(f"[t-SNE] Saved point metadata: {csv_path}")

def plot_tsne(model, loader, device, epoch=None, title="valid", result_dir="",
              label_to_name_dict=None, max_samples=3000, writer=None,
              sat_scale=0.85, light_shift=0.01):
    save_dir = os.path.join(result_dir, title)
    os.makedirs(save_dir, exist_ok=True)

    # #TSNE: Use an independent loader with saved IDs, fixed crops and fixed order.
    fixed_loader, sample_metadata = _fixed_tsne_loader(loader, max_samples, save_dir)
    samples = _collect_tsne_samples(model, fixed_loader, max_samples, title, dimensions=3)
    if samples is None:
        return
    embeddings_np, labels_np, captions, lengths = samples

    print(f"[t-SNE] Running 3D t-SNE on {len(embeddings_np)} samples...")
    X = TSNE(
        n_components=3,
        perplexity=min(30, len(embeddings_np) - 1),  # #TSNE: Support small fixed subsets.
        metric="cosine",
        random_state=42
    ).fit_transform(embeddings_np)

    unique_labels = np.sort(np.unique(labels_np))
    num_classes = len(unique_labels)

    # --- Glasbey (first K) + softening ---
    style_colors = make_style_colors_glasbey_first_k(
        unique_labels,
        label_to_name_dict=label_to_name_dict,
        sat_scale=sat_scale,
        light_shift=light_shift,
    )

    # --- Plot ---
    fig = plt.figure(figsize=(6.0, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    style_3d_axes(ax)
    ax.view_init(elev=18, azim=35)

    for label in unique_labels:
        idx = labels_np == label
        name = label_to_name_dict.get(label, str(label)) if label_to_name_dict else str(label)

        ax.scatter(
            X[idx, 0], X[idx, 1], X[idx, 2],
            label=name,
            s=10,
            alpha=0.75,
            color=style_colors[label],
            edgecolors="none",
            rasterized=True
        )

    # ax.set_title(f"t-SNE (3D) of $z_{{style}}$ ({title})", fontsize=11, pad=10)
    try:
        ax.set_box_aspect([1, 1, 1])
    except Exception:
        pass
    set_axes_equal(ax, X)
    

    # #TSNE: Show every style name, including runs with more than 15 styles.
    handles, legend_labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles, legend_labels,
            frameon=False,
            fontsize=8,
            markerscale=1.6,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0.0,
            ncol=max(1, (num_classes + 19) // 20),
        )

    png_path = os.path.join(save_dir, f"tsne3d_epoch{epoch:03d}.png")
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    print(f"[t-SNE] Saved → {png_path}")

    if writer is not None:
        writer.add_figure(f"{title.capitalize()}/t-SNE-3D", fig, global_step=epoch)

    plt.close(fig)

    # #TSNE: Reuse the style plot coordinates for the caption plot and CSV table.
    _save_caption_outputs(X, labels_np, captions, save_dir, epoch, title,
                          label_to_name_dict, writer, dimensions=3,
                          sample_metadata=sample_metadata, lengths=lengths)


def plot_tsne_2d(
    model,
    loader,
    device,
    epoch=None,
    title="valid",
    result_dir="",
    label_to_name_dict=None,
    max_samples=3000,
    writer=None,
    sat_scale=0.85,
    light_shift=0.01,
    # plot tuning
    figsize=(6.0, 6.0),
    dpi=300,
    s=5,
    alpha=0.70,
    grid_alpha=0.25,
    grid_lw=0.5,
    limit_pad=0.02,
    show_ticks=False,
    show_legend=True,  # #TSNE: Show style labels by default in the 2D variant too.
):
    save_dir = os.path.join(result_dir, title)
    os.makedirs(save_dir, exist_ok=True)

    # #TSNE: Reuse the same saved IDs and crop seeds in the 2D variant.
    fixed_loader, sample_metadata = _fixed_tsne_loader(loader, max_samples, save_dir)
    samples = _collect_tsne_samples(model, fixed_loader, max_samples, title, dimensions=2)
    if samples is None:
        return
    embeddings_np, labels_np, captions, lengths = samples

    print(f"[t-SNE] Running 2D t-SNE on {len(embeddings_np)} samples...")
    X = TSNE(
        n_components=2,
        perplexity=min(30, len(embeddings_np) - 1),  # #TSNE: Support small fixed subsets.
        metric="cosine",
        random_state=42
    ).fit_transform(embeddings_np)

    unique_labels = np.sort(np.unique(labels_np))
    num_classes = len(unique_labels)

    # Same palette logic as 3D
    style_colors = make_style_colors_glasbey_first_k(
        unique_labels,
        label_to_name_dict=label_to_name_dict,
        sat_scale=sat_scale,
        light_shift=light_shift,
    )

    # --- Plot ---
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_facecolor("white")

    # faint black grid (paper-friendly)
    ax.grid(True, linewidth=grid_lw, color=(0, 0, 0, grid_alpha))

    # tight limits (reduces whitespace)
    xmin, ymin = X.min(axis=0)
    xmax, ymax = X.max(axis=0)
    dx = max(xmax - xmin, 1e-9)
    dy = max(ymax - ymin, 1e-9)
    ax.set_xlim(xmin - limit_pad * dx, xmax + limit_pad * dx)
    ax.set_ylim(ymin - limit_pad * dy, ymax + limit_pad * dy)
    ax.margins(0)

    for label in unique_labels:
        idx = labels_np == label
        name = label_to_name_dict.get(label, str(label)) if label_to_name_dict else str(label)

        ax.scatter(
            X[idx, 0], X[idx, 1],
            label=name,
            s=s,
            alpha=alpha,
            color=style_colors[label],
            edgecolors="none",
            rasterized=True
        )

    # optional ticks (usually off for subpanels)
    if not show_ticks:
        ax.set_xticks([])
        ax.set_yticks([])

    # #TSNE: Keep all style names visible instead of hiding legends above 15 classes.
    if show_legend:
        handles, legend_labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, legend_labels, frameon=False, fontsize=8,
                      loc="upper left", bbox_to_anchor=(1.02, 1.0),
                      ncol=max(1, (num_classes + 19) // 20))

    png_path = os.path.join(save_dir, f"tsne2d_epoch{epoch:03d}.png")
    plt.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.01)
    print(f"[t-SNE] Saved → {png_path}")

    if writer is not None:
        writer.add_figure(f"{title.capitalize()}/t-SNE-2D", fig, global_step=epoch)

    plt.close(fig)

    # #TSNE: Keep both 2D views on the same projection and export point metadata.
    _save_caption_outputs(X, labels_np, captions, save_dir, epoch, title,
                          label_to_name_dict, writer, dimensions=2, dpi=dpi,
                          sample_metadata=sample_metadata, lengths=lengths)
