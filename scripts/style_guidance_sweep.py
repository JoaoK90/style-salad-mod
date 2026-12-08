"""Generate the same motions at several style-guidance strengths, for visual inspection.

    python scripts/style_guidance_sweep.py --config configs/exp2_baseline.yaml \
        --checkpoint_path checkpoints/t2sm/exp2_baseline/epoch_0300.ckpt \
        --ref_motion_ids 031871 030191 --strengths 0 4 8 16 32 64 --output_dir outputs/sg_sweep

Every strength uses the same seed, so the initial noise is identical and only the gradient
style guidance (``model.style_guidance``) changes. Output layout:

    <output_dir>/<ref id>_<style>/reference.mp4|.bvh
    <output_dir>/<ref id>_<style>/sg<strength>/sampleXX.mp4|.bvh
    <output_dir>/summary.csv   one row per generated sample: classifier probability of the
                               reference style, top-1 style, cosine between the style of the
                               generated clip and the reference style
    <output_dir>/summary.png   mean probability and cosine against the strength, one line per reference
"""
import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

from salad.utils.motion_process import recover_from_ric  # noqa: E402
from style_salad.config import (  # noqa: E402
    add_style_guidance_schedule_arguments, checkpoint_path, load_config, set_style_guidance_schedule,
)
from style_salad.data.style100 import Dataset100STYLE  # noqa: E402
from style_salad.evaluation.evaluators import (  # noqa: E402
    FeatureNormalization, configured_classifier, configured_normalization, renormalize,
)
from style_salad.models.checkpoints import load_checkpoint  # noqa: E402
from style_salad.models.t2sm import GuidanceSchedule, Text2StylizedMotion  # noqa: E402
from style_salad.utils.random_state import set_seed  # noqa: E402
from style_salad.utils.render import save_motion  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--ref_motion_ids", nargs="+", default=["031871"])
    parser.add_argument("--caption", default="a person walks forward")
    parser.add_argument("--strengths", nargs="+", type=float, default=[0, 4, 8, 16, 32, 64])
    parser.add_argument("--num_samples", type=int, default=3, help="Generated samples per strength")
    parser.add_argument("--output_length", type=int, default=120)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no_render", action="store_true", help="Only the summary (no MP4/BVH)")
    parser.add_argument("--output_dir", default="outputs/style_guidance_sweep")
    add_style_guidance_schedule_arguments(parser)
    return parser.parse_args()


def strength_tag(value):
    return f"sg{value:g}".replace(".", "p")


def main():
    args = parse_args()
    config = load_config(args.config, flat_result_dir=True)
    set_style_guidance_schedule(config, args)
    if args.checkpoint_path:
        config["checkpoint_path"] = args.checkpoint_path
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(config["random_seed"])
    model = Text2StylizedMotion.from_config(config["model"], device)
    load_checkpoint(model, checkpoint_path(config))
    model.eval()
    classifier, labels = configured_classifier(config, device)  # eval mode: deterministic
    label_of_style = labels.label_of_style()
    dataset = Dataset100STYLE(config["dataset_style"])
    generator_stats = FeatureNormalization(config["dataset_style"]["mean_path"], config["dataset_style"]["std_path"],
                                           device)
    style_stats = configured_normalization(config, "style", device)

    output_dir = Path(args.output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    rows = []
    n, length = args.num_samples, args.output_length
    for ref_id in args.ref_motion_ids:
        clip = dataset.items[dataset.index_of(ref_id)]
        reference, _ = dataset.centered_window(clip)
        ref_dir = output_dir / f"{ref_id}_{clip.style_name}"
        ref_dir.mkdir()
        references = reference[None].to(device).repeat(n, 1, 1)
        if not args.no_render:
            joints = recover_from_ric(generator_stats.to_physical(references[:1]), 22)[0].cpu().numpy()
            save_motion(joints, str(ref_dir / "reference.mp4"), fps=20)
        target_label = label_of_style[clip.style_name]
        for strength in args.strengths:
            model.style_guidance = float(strength)
            set_seed(args.seed)  # same initial noise for every strength
            lengths = torch.full((n,), length, dtype=torch.long, device=device)
            generated = model.generate(references, [args.caption] * n, lengths,
                                       torch.full((n,), len(reference), dtype=torch.long, device=device),
                                       num_inference_steps=args.num_inference_steps)
            with torch.no_grad():
                probs = classifier(renormalize(generated, generator_stats, style_stats)).softmax(dim=1)
                cosine = (model.encode_style(generated, lengths) * model.encode_style(references[:1], torch.tensor(
                    [len(reference)], device=device))).sum(dim=1)
            joints = recover_from_ric(generator_stats.to_physical(generated), 22).cpu().numpy()
            strength_dir = ref_dir / strength_tag(strength)
            strength_dir.mkdir()
            for i in range(n):
                if not args.no_render:
                    save_motion(joints[i], str(strength_dir / f"sample{i:02d}.mp4"), fps=20)
                rows.append({
                    "ref_motion_id": ref_id, "ref_style": clip.style_name, "strength": strength, "sample": i,
                    "p_ref_style": float(probs[i, target_label]),
                    "top1_style": labels.style_of_label[int(probs[i].argmax())],
                    "style_cosine": float(cosine[i]),
                })
            mean_p = np.mean([r["p_ref_style"] for r in rows[-n:]])
            print(f"{ref_id} {clip.style_name} strength={strength:g}: mean p({clip.style_name})={mean_p:.3f}")

    with (output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    schedule = config["model"].get("style_guidance_schedule")
    GuidanceSchedule.from_config(schedule)  # validated
    (output_dir / "settings.json").write_text(json.dumps({
        "config": args.config, "checkpoint": checkpoint_path(config), "caption": args.caption,
        "strengths": args.strengths, "num_samples": n, "output_length": length, "seed": args.seed,
        "num_inference_steps": args.num_inference_steps, "text_weight": model.text_weight,
        "style_weight": model.style_weight, "style_guidance_schedule": schedule,
    }, indent=2) + "\n")
    plot_summary(rows, output_dir / "summary.png")
    print(f"[saved] {output_dir}")


def plot_summary(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, ax, title in (("p_ref_style", axes[0], "Classifier probability of the reference style"),
                           ("style_cosine", axes[1], "Cosine(style of output, reference style)")):
        for ref in dict.fromkeys((r["ref_motion_id"], r["ref_style"]) for r in rows):
            selected = [r for r in rows if (r["ref_motion_id"], r["ref_style"]) == ref]
            strengths = sorted({r["strength"] for r in selected})
            means = [np.mean([r[key] for r in selected if r["strength"] == s]) for s in strengths]
            ax.plot(strengths, means, marker="o", label=f"{ref[1]} ({ref[0]})")
        ax.set_xscale("symlog", linthresh=1)
        ax.set_xlabel("style_guidance (gradient step size)")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
