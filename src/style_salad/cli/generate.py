"""Generate motions for one caption in the style of one 100STYLE reference clip.

    python -m style_salad.cli.generate --config configs/exp2_baseline.yaml --ref_motion_id 031871 \
        --caption "a person walks forward" --num_samples 4 --output_length 120

Slot 0 of the outputs is the reference clip itself (its centered window); slots 1 to
num_samples-1 are generated. The output folder gets sampleXX_rep00.mp4 and .bvh per slot,
bvh_metadata.json, results.npy (joints [num_samples, 22, 3, frames], the MDM layout) and
metadata.json. The last line printed is "[saved] <output folder>" (read by scripts/generate.sh).
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch

from salad.utils.motion_process import recover_from_ric
from style_salad.config import (
    add_style_guidance_schedule_arguments, checkpoint_path, load_config, set_alpha, set_style_guidance_schedule,
)
from style_salad.data.style100 import Dataset100STYLE
from style_salad.evaluation.evaluators import FeatureNormalization
from style_salad.models.checkpoints import load_checkpoint
from style_salad.models.t2sm import Text2StylizedMotion
from style_salad.utils.random_state import set_seed
from style_salad.utils.render import save_motion


def parse_args():
    parser = argparse.ArgumentParser(description="Generate stylized motions from one reference clip.")
    parser.add_argument("--config", required=True, help="Experiment YAML file")
    parser.add_argument("--ref_motion_id", required=True, help="100STYLE motion ID of the style reference")
    parser.add_argument("--caption", help="Text prompt (default: the caption of the reference's content)")
    parser.add_argument("--num_samples", type=int, default=8, help="Number of outputs, the reference slot included")
    parser.add_argument("--output_length", type=int, default=68, help="Generated frames (a multiple of 4)")
    parser.add_argument("--seed", type=int, help="Override random_seed")
    parser.add_argument("--text_weight", type=float, help="Override model.text_weight (classifier-free text guidance)")
    parser.add_argument("--style_weight", type=float,
                        help="Override model.style_weight (classifier-free style guidance; 0 = text only)")
    parser.add_argument("--style_guidance", type=float,
                        help="Override model.style_guidance (gradient style guidance step size; 0 = off)")
    add_style_guidance_schedule_arguments(parser)
    parser.add_argument("--alpha", type=float, help="Style/content preference in [0, 1] (loss-conditional models)")
    parser.add_argument("--checkpoint_path", help="Exact checkpoint path")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Reverse diffusion steps")
    parser.add_argument("--output_tag", help="Extra folder level under the run's result folder")
    parser.add_argument("--output_dir", help="Exact output folder (replaces the default layout)")
    return parser.parse_args()


def slug(text, max_length=80):
    """A file-name-safe version of ``text``."""
    text = "".join(c if c.isalnum() or c in " _-.,()[]{}" else "_" for c in text.strip())
    return "_".join(text.split())[:max_length].rstrip("_")


def default_output_dir(config, ref_motion_id, caption, output_tag=None):
    """<result_dir>/[<tag>/]<reference id>/<w{style_weight}_g{style_guidance}[_a{alpha}]>/<caption>."""
    model = config["model"]
    settings = [("w", model.get("style_weight")), ("g", model.get("style_guidance"))]
    conditional = model.get("loss_conditional", {})
    if conditional.get("enabled", False):
        settings.append(("a", conditional.get("inference_alpha", 0.5)))
    tag = "_".join(prefix + str(float(value)).replace(".", "p") for prefix, value in settings if value is not None)
    parts = [config["result_dir"]] + ([slug(output_tag)] if output_tag else [])
    return os.path.join(*parts, ref_motion_id, tag or "default", slug(caption))


def main():
    args = parse_args()
    config = load_config(args.config, flat_result_dir=True)
    if args.seed is not None:
        config["random_seed"] = args.seed
    for key in ("text_weight", "style_weight", "style_guidance"):
        if getattr(args, key) is not None:
            config["model"][key] = getattr(args, key)
    set_alpha(config, args.alpha)
    set_style_guidance_schedule(config, args)
    if args.checkpoint_path is not None:
        config["checkpoint_path"] = args.checkpoint_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config["random_seed"])
    model = Text2StylizedMotion.from_config(config["model"], device)
    load_checkpoint(model, checkpoint_path(config))
    model.eval()
    dataset = Dataset100STYLE(config["dataset_style"])
    clip = dataset.items[dataset.index_of(args.ref_motion_id)]
    reference, _ = dataset.centered_window(clip)
    caption = args.caption if args.caption is not None else dataset.caption(clip)
    output_dir = args.output_dir or default_output_dir(config, args.ref_motion_id, caption, args.output_tag)
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)  # no stale samples of an earlier run
    os.makedirs(output_dir)

    # Slot 0 is generated too (and discarded): the batch keeps the random noise of every slot.
    n, length = args.num_samples, args.output_length
    references = reference[None].to(device).repeat(n, 1, 1)
    generated = model.generate(references, [caption] * n, torch.full((n,), length, dtype=torch.long, device=device),
                               torch.full((n,), len(reference), dtype=torch.long, device=device),
                               num_inference_steps=args.num_inference_steps)
    stats = FeatureNormalization(config["dataset_style"]["mean_path"], config["dataset_style"]["std_path"], device)
    generated_joints = recover_from_ric(stats.to_physical(generated), 22).cpu().numpy()
    reference_joints = recover_from_ric(stats.to_physical(references), 22)[0].cpu().numpy()

    motions = np.zeros((n, 22, 3, length), dtype=np.float32)
    lengths = np.full(n, length, dtype=np.int32)
    for slot in range(n):
        joints = (reference_joints if slot == 0 else generated_joints[slot])[:length].astype(np.float32)
        lengths[slot] = len(joints)  # the reference may be shorter than output_length
        motions[slot, :, :, :len(joints)] = joints.transpose(1, 2, 0)
        save_motion(joints, os.path.join(output_dir, f"sample{slot:02d}_rep00.mp4"), fps=20)
    np.save(os.path.join(output_dir, "results.npy"), {
        "motion": motions, "text": ["[REF]"] + [caption] * (n - 1), "lengths": lengths,
        "num_samples": n, "num_repetitions": 1,
    })

    model_config = config["model"]
    metadata = {
        "caption": caption,
        "ref_motion_id": str(args.ref_motion_id),
        "seed": int(config["random_seed"]),
        "num_samples": n,
        "output_length": length,
        "num_inference_steps": args.num_inference_steps,
        "text_weight": float(model_config.get("text_weight", 0.0)),
        "style_weight": float(model_config.get("style_weight", 0.0)),
        "style_guidance": float(model_config.get("style_guidance", 0.0)),
        "style_guidance_schedule": model_config.get("style_guidance_schedule"),
        "alpha": model_config.get("loss_conditional", {}).get("inference_alpha"),
        "checkpoint": checkpoint_path(config),
        "output_dir": output_dir,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    print(f"[saved] {output_dir}")


if __name__ == "__main__":
    main()
