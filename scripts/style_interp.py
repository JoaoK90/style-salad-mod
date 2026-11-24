#!/usr/bin/env python
"""Style-embedding interpolation between two styles (HTI, 2026-11-20).

For each checkpoint: computes the style embeddings s of both styles (cluster centroids
or reference clips), walks between them in N steps, generates one motion per step with
the SAME caption and the SAME initial noise, and measures whether the path "breaks".

Example (from the style-salad root, with the conda env active):
  python scripts/style_interp.py --config configs/exp2_baseline.yaml \
      --checkpoints ep150=checkpoints/t2sm/exp2_baseline/epoch_0150.ckpt \
                    ep300=checkpoints/t2sm/exp2_baseline/epoch_0300.ckpt

Output in artifacts/hti_inference/interp_<A>-<B>_<caption>/:
  bvh/              only .bvh files: ref_<A>.bvh, ref_<B>.bvh and <checkpoint>_t<0.00..1.00>.bvh
  <checkpoint>/     joints.npy (steps x frames x 22 x 3) and steps.csv
  steps_all.csv     one row per step: p(A), p(B), cosine to A and B, jump to the next step
  summary.csv       one row per checkpoint: cluster distance and signs of breaking
  interp.png        curves per checkpoint
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/exp2_baseline.yaml")
    p.add_argument("--checkpoints", nargs="+", required=True, help="label=checkpoint path")
    p.add_argument("--style_a", default="031871", help="Motion ID of a clip of style A (031871 = Drunk)")
    p.add_argument("--style_b", default="034114", help="Motion ID of a clip of style B (034114 = Neutral, 035071 = Quail)")
    p.add_argument("--endpoint", choices=["centroid", "reference"], default="centroid",
                   help="centroid: mean of all clips of the style; reference: only the given clip")
    p.add_argument("--mode", choices=["slerp", "lerp"], default="slerp",
                   help="slerp walks on the |s|=1 sphere (where real s live); lerp walks in a straight line")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--caption", default="a person walks forward")
    p.add_argument("--length", type=int, default=120, help="generated frames (multiple of 4)")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--style_guidance", type=float, default=None, help="default: the config value")
    p.add_argument("--alpha", type=float, default=None, help="only for conditional checkpoints")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--momask_dir", default=os.environ.get("MOMASK_BVH_DIR", "../momask-bvh"))
    p.add_argument("--no_bvh", action="store_true")
    args = p.parse_args(argv)
    if args.steps < 2 or args.length % 4:
        p.error("--steps must be >= 2 and --length a multiple of 4")
    return args


# ---------------------------------------------------------------- geometry
def make_path(a, b, ts, mode):
    """a, b: vectors [D]. Returns [len(ts), D]."""
    if mode == "lerp":
        return torch.stack([(1 - t) * a + t * b for t in ts])
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    omega = torch.acos((a * b).sum().clamp(-1.0, 1.0))
    if float(omega) < 1e-4:
        return torch.stack([F.normalize((1 - t) * a + t * b, dim=-1) for t in ts])
    s = torch.sin(omega)
    return torch.stack([(torch.sin((1 - t) * omega) / s) * a + (torch.sin(t * omega) / s) * b for t in ts])


# ---------------------------------------------------------------- model
@torch.no_grad()
def embed_windows(model, windows, seed, batch_size=32):
    """windows: list of tensors [T_i, 263] (normalized). Returns normalized s [N, D]."""
    torch.manual_seed(seed)  # the VAE encoder samples z; same seed = same z
    out = []
    for start in range(0, len(windows), batch_size):
        chunk = windows[start:start + batch_size]
        lengths = torch.tensor([w.shape[0] for w in chunk], device=model.device)
        motion = torch.zeros(len(chunk), int(lengths.max()), chunk[0].shape[1], device=model.device)
        for i, w in enumerate(chunk):
            motion[i, :w.shape[0]] = w.to(model.device)
        latent, mask = model._encode_motion_latent(motion, lengths)
        out.append(model._extract_style_embedding(latent, mask).float())
    return torch.cat(out)


def generate_path(model, ref_window, path, caption, length, num_inference_steps, seed, alpha=None):
    """Generates one motion per row of `path` (style embeddings), with the same caption and noise."""
    device = model.device
    steps = path.shape[0]
    motion = ref_window.unsqueeze(0).repeat(steps, 1, 1).to(device)
    style_lengths = torch.full((steps,), ref_window.shape[0], dtype=torch.long, device=device)
    gen_lengths = torch.full((steps,), length, dtype=torch.long, device=device)
    conditional = getattr(model, "tradeoff_conditioner", None) is not None
    ctx = model._prepare_sampling_context(motion, [caption] * steps, gen_lengths, style_lengths,
                                          num_inference_steps=num_inference_steps,
                                          alpha=alpha if conditional else None)
    style = path.to(device=device, dtype=torch.float32)
    ctx["style"] = style  # target of the style guidance
    with torch.no_grad():
        ctx["conditioned_style"] = model.tradeoff_conditioner(style, ctx["alpha"]) if conditional else style
    shape = [int(x) for x in ctx["z_shape"]]
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn([1] + shape[1:], generator=generator).to(device) * model.scheduler.init_noise_sigma
    z = z.repeat(steps, 1, 1, 1)  # same noise for every step: only the style changes
    features, _ = model._generate_from_noise_with_step_guidance(z, ctx, {"num_inference_steps": num_inference_steps})
    return features.detach().float(), gen_lengths


def path_metrics(ts, probs, cls_a, cls_b, cos_a, cos_b, joints):
    p_a, p_b = probs[:, cls_a], probs[:, cls_b]
    share = p_b / np.clip(p_a + p_b, 1e-8, None)
    jumps = np.linalg.norm(joints[1:] - joints[:-1], axis=-1).mean(axis=(1, 2))  # meters
    rows = []
    for k, t in enumerate(ts):
        rows.append({"step": k, "t": round(float(t), 4), "p_A": float(p_a[k]), "p_B": float(p_b[k]),
                     "share_B": float(share[k]), "p_other": float(1 - p_a[k] - p_b[k]),
                     "argmax": int(probs[k].argmax()), "cos_A": float(cos_a[k]), "cos_B": float(cos_b[k]),
                     "jump_to_next_m": float(jumps[k]) if k < len(jumps) else ""})
    slope = np.diff(share) * (len(ts) - 1)
    summary = {
        "share_B_start": float(share[0]), "share_B_end": float(share[-1]),
        "share_B_monotonic": bool(np.all(np.diff(share) >= -0.02)),
        "max_share_slope": float(slope.max()) if len(slope) else float("nan"),
        "max_p_other": float((1 - p_a - p_b).max()),
        "max_jump_over_median": float(jumps.max() / max(np.median(jumps), 1e-8)),
        "cos_B_monotonic": bool(np.all(np.diff(cos_b) >= -0.01)),
    }
    return rows, summary


class BVHWriter:
    """Same MoMask converter used by scripts/generate.sh."""

    def __init__(self, momask_dir):
        self.dir = Path(momask_dir).resolve()
        if not (self.dir / "visualization/joints2bvh.py").is_file():
            raise FileNotFoundError(f"MoMask converter not found in {self.dir} (use --momask_dir)")
        sys.path.insert(0, str(self.dir))
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            from visualization.joints2bvh import Joint2BVHConvertor
            self.converter = Joint2BVHConvertor()
        finally:
            os.chdir(cwd)

    def write(self, joints, path):
        target = str(Path(path).resolve())
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            self.converter.convert(joints.astype(np.float64), target, iterations=10, foot_ik=False)
        finally:
            os.chdir(cwd)


def slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def main(argv=None):
    args = parse_args(argv)
    from style_salad.data.dataset import Dataset100STYLE
    from style_salad.evaluation.evaluator_wrapper import StyleClassification
    from style_salad.experiments.get_teaser_current import find_index_by_motion_id, get_eval_window
    from style_salad.models.t2sm import Text2StylizedMotion
    from style_salad.models.tradeoff import load_adaptation_state
    from style_salad.training.epoch_eval import classifier_labels
    from style_salad.utils.motion import recover_from_ric

    if not torch.cuda.is_available():
        print("WARNING: no CUDA; running on the CPU (slow).")
    config = yaml.safe_load(Path(args.config).read_text())
    model_cfg = dict(config["model"])
    if args.style_guidance is not None:
        model_cfg["style_guidance"] = args.style_guidance
    if args.alpha is not None:
        if not model_cfg.get("loss_conditional", {}).get("enabled", False):
            raise SystemExit("--alpha needs a config with model.loss_conditional.enabled: true")
        model_cfg["loss_conditional"] = dict(model_cfg["loss_conditional"], inference_alpha=args.alpha)

    model = Text2StylizedMotion(model_cfg).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    model.eval().requires_grad_(False)
    device = model.device

    ds = Dataset100STYLE(config["dataset_style"])
    mean = torch.tensor(np.load(config["dataset_style"]["mean_path"]), dtype=torch.float32, device=device)
    std = torch.tensor(np.load(config["dataset_style"]["std_path"]), dtype=torch.float32, device=device)
    style_mean = torch.tensor(np.load(config["style_mean_path"]), dtype=torch.float32, device=device)
    style_std = torch.tensor(np.load(config["style_std_path"]), dtype=torch.float32, device=device)

    def window_of(index):
        _, window, length, _ = get_eval_window(ds, index)
        return window[:length]

    ends = {}
    for key, motion_id in (("A", args.style_a), ("B", args.style_b)):
        index = find_index_by_motion_id(ds, motion_id)
        style_idx = ds.items[index]["style_idx"]
        members = [i for i, item in enumerate(ds.items) if item["style_idx"] == style_idx]
        ends[key] = {"motion_id": motion_id, "name": ds.idx_to_style[style_idx], "index": index,
                     "window": window_of(index), "members": members}
    name_a, name_b = ends["A"]["name"], ends["B"]["name"]
    print(f"[interp] A = {name_a} ({len(ends['A']['members'])} clips), B = {name_b} ({len(ends['B']['members'])} clips)")

    nclasses = int(config.get("style_classifier_nclasses", 47))
    labels = classifier_labels(config["style_name_dict_path"], nclasses)
    cls_a, cls_b = labels[args.style_a], labels[args.style_b]
    classifier = StyleClassification(nclasses=nclasses).to(device)
    classifier.load_state_dict(torch.load(config["style_classifier_path"], map_location=device, weights_only=True))
    classifier.eval().requires_grad_(False)

    root = Path(args.output_dir or f"artifacts/hti_inference/interp_{name_a}-{name_b}_{slug(args.caption)}")
    root.mkdir(parents=True, exist_ok=True)
    ts = np.linspace(0.0, 1.0, args.steps)
    all_rows, summaries, joints_by_label = [], [], {}

    for spec in args.checkpoints:
        label, _, path = spec.partition("=")
        if not path or not Path(path).is_file():
            print(f"[interp] SKIP {label}: checkpoint not found ({path})")
            continue
        load_adaptation_state(model, torch.load(path, map_location=device, weights_only=True))
        model.eval().requires_grad_(False)

        emb = {k: embed_windows(model, [window_of(i) for i in e["members"]], args.seed) for k, e in ends.items()}
        ref = {k: embed_windows(model, [e["window"]], args.seed)[0] for k, e in ends.items()}
        cent = {k: F.normalize(v.mean(0), dim=-1) for k, v in emb.items()}
        within = {k: float((emb[k] @ cent[k]).mean()) for k in emb}
        between = float(cent["A"] @ cent["B"])
        separation = (1 - between) / max(((1 - within["A"]) + (1 - within["B"])) / 2, 1e-8)
        a, b = (cent["A"], cent["B"]) if args.endpoint == "centroid" else (ref["A"], ref["B"])
        path_s = make_path(a, b, [float(t) for t in ts], args.mode)

        features, lengths = generate_path(model, ends["A"]["window"], path_s, args.caption, args.length,
                                          args.num_inference_steps, args.seed, args.alpha)
        with torch.no_grad():
            physical = features * std + mean
            logits = classifier((physical - style_mean) / style_std, lengths=lengths.tolist())
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            gen_s = embed_windows(model, list(features), args.seed)
            cos_a = (gen_s @ F.normalize(a, dim=-1)).cpu().numpy()
            cos_b = (gen_s @ F.normalize(b, dim=-1)).cpu().numpy()
            joints = recover_from_ric(physical, 22).cpu().numpy()  # [steps, frames, 22, 3]

        rows, summary = path_metrics(ts, probs, cls_a, cls_b, cos_a, cos_b, joints)
        run_dir = root / label
        run_dir.mkdir(exist_ok=True)
        np.save(run_dir / "joints.npy", joints)
        with (run_dir / "steps.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        all_rows += [{"checkpoint": label, **r} for r in rows]
        summaries.append({"checkpoint": label, "path": path, "centroid_cos": between,
                          "cohesion_A": within["A"], "cohesion_B": within["B"], "separation": separation, **summary})
        joints_by_label[label] = joints
        print(f"[interp] {label}: centroid cos={between:.3f}, separation={separation:.2f}, "
              f"share_B {summary['share_B_start']:.2f}->{summary['share_B_end']:.2f}, "
              f"max slope {summary['max_share_slope']:.2f}, max jump/median {summary['max_jump_over_median']:.2f}")

    if not summaries:
        raise SystemExit("No checkpoint found.")
    for name, rows in (("steps_all.csv", all_rows), ("summary.csv", summaries)):
        with (root / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (root / "settings.json").write_text(json.dumps({**vars(args), "style_a_name": name_a, "style_b_name": name_b,
                                                    "classifier_labels": {name_a: cls_a, name_b: cls_b}},
                                                   indent=2, ensure_ascii=False) + "\n")
    plot(root, all_rows, summaries, name_a, name_b)

    if not args.no_bvh:
        writer = BVHWriter(args.momask_dir)
        bvh_dir = root / "bvh"
        bvh_dir.mkdir(exist_ok=True)
        for old in bvh_dir.glob("*.bvh"):
            old.unlink()
        for key, e in ends.items():
            with torch.no_grad():
                ref_joints = recover_from_ric(e["window"].to(device) * std + mean, 22).cpu().numpy()
            writer.write(ref_joints, bvh_dir / f"ref_{e['name']}.bvh")
        for label, joints in joints_by_label.items():
            for k, t in enumerate(ts):
                writer.write(joints[k], bvh_dir / f"{label}_t{t:.2f}.bvh")
        print(f"[interp] BVHs in {bvh_dir}")
    print(f"[interp] Results in {root}")


def plot(root, rows, summaries, name_a, name_b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for summary in summaries:
        label = summary["checkpoint"]
        mine = [r for r in rows if r["checkpoint"] == label]
        t = [r["t"] for r in mine]
        axes[0].plot(t, [r["share_B"] for r in mine], marker="o", markersize=3, label=label)
        axes[1].plot(t[:-1], [r["jump_to_next_m"] for r in mine[:-1]], marker="o", markersize=3, label=label)
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    axes[0].set(xlabel=f"t ({name_a} → {name_b})", ylabel=f"p({name_b}) / (p({name_a}) + p({name_b}))",
                title="Style classifier along the path", ylim=(-0.05, 1.05))
    axes[1].set(xlabel="t", ylabel="mean joint displacement (m)", title="Jump between neighboring steps")
    labels = [s["checkpoint"] for s in summaries]
    axes[2].bar(labels, [s["separation"] for s in summaries], color="#7F77DD")
    axes[2].set(ylabel="cluster separation", title=f"{name_a} vs {name_b} in the style space")
    axes[2].tick_params(axis="x", rotation=45)
    for ax in axes[:2]:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[2].grid(alpha=0.25, axis="y")
    fig.tight_layout()
    fig.savefig(root / "interp.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
