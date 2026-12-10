"""BVH examples for one trained model, and the style-switching test (T1).

    python scripts/overnight_infer.py examples --config configs/overnight/t2_supcon_t025.yaml \
        --checkpoint_path trained/overnight/t2_supcon_t025/epoch_0300.ckpt --output_dir results/T2/bvh
    python scripts/overnight_infer.py switch --config configs/exp2_baseline.yaml \
        --checkpoint_path checkpoints/t2sm/exp2_baseline/epoch_0300.ckpt --output_dir results/T1

examples:  default/<style>/sampleXX.bvh       (Drunk 031871 and Aeroplane 030041, SG of the config)
           sg<16|32|64>/<style>/sampleXX.bvh  (style guidance sweep)
           interp/t<0.00..1.00>.bvh           (Drunk -> Aeroplane; slerp of s for HyperLoRA
                                              models, mixed attention outputs for style attention)
           gamma<g>/<style>/sampleXX.bvh      (--gammas: StyleMotif cross-norm gamma, S5 only)
switch:    alternate_T<steps>/                (style A on even DDIM steps, B on odd ones)
           switch_T<percent>/                 (A for the first T% of 50 steps, then B)
           vblend_w<w>/                       (every step: v = (1-w) v_A + w v_B, also the guidance)
Each folder has summary.csv: classifier probabilities of both styles and the top-1 style.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

from salad.utils.motion_process import recover_from_ric  # noqa: E402
from style_salad.config import checkpoint_path, load_config  # noqa: E402
from style_salad.data.style100 import Dataset100STYLE  # noqa: E402
from style_salad.evaluation.evaluators import (  # noqa: E402
    FeatureNormalization, configured_classifier, configured_normalization, renormalize,
)
from style_salad.models.checkpoints import load_checkpoint  # noqa: E402
from style_salad.models.t2sm import Text2StylizedMotion  # noqa: E402
from style_salad.models.transformer import StyleTokens  # noqa: E402
from style_salad.utils.random_state import set_seed  # noqa: E402
from style_salad.utils.render import export_bvh  # noqa: E402

CAPTION = "a person walks forward"


class Runner:
    def __init__(self, args):
        config = load_config(args.config, flat_result_dir=True)
        if args.checkpoint_path:
            config["checkpoint_path"] = args.checkpoint_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(config["random_seed"])
        self.model = Text2StylizedMotion.from_config(config["model"], self.device)
        load_checkpoint(self.model, checkpoint_path(config))
        self.model.eval()
        self.base_guidance = self.model.style_guidance
        self.classifier, labels = configured_classifier(config, self.device)
        self.labels = labels
        self.label_of_style = labels.label_of_style()
        self.dataset = Dataset100STYLE(config["dataset_style"])
        self.gen_stats = FeatureNormalization(config["dataset_style"]["mean_path"],
                                              config["dataset_style"]["std_path"], self.device)
        self.style_stats = configured_normalization(config, "style", self.device)
        self.args = args

    def reference(self, motion_id):
        clip = self.dataset.items[self.dataset.index_of(motion_id)]
        window, _ = self.dataset.centered_window(clip)
        return clip.style_name, window

    def context(self, window, n, steps):
        lengths = torch.full((n,), self.args.length, dtype=torch.long, device=self.device)
        refs = window[None].to(self.device).repeat(n, 1, 1)
        ref_lengths = torch.full((n,), len(window), dtype=torch.long, device=self.device)
        return self.model.prepare_sampling(refs, [CAPTION] * n, lengths, ref_lengths, steps)

    def noise(self, ctx, seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(ctx.z_shape, generator=generator).to(self.device) * self.model.scheduler.init_noise_sigma

    def save(self, generated, folder, names, styles):
        """Save BVH files and return classifier rows."""
        folder.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            probs = self.classifier(renormalize(generated, self.gen_stats, self.style_stats)).softmax(dim=1)
        joints = recover_from_ric(self.gen_stats.to_physical(generated), 22).cpu().numpy()
        rows = []
        for i, name in enumerate(names):
            export_bvh(joints[i], folder / f"{name}.bvh")
            row = {"file": f"{folder.name}/{name}.bvh"}
            for style in styles:
                row[f"p_{style}"] = round(float(probs[i, self.label_of_style[style]]), 4)
            row["top1"] = self.labels.style_of_label[int(probs[i].argmax())]
            rows.append(row)
        return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def slerp(a, b, t):
    omega = torch.acos((a * b).sum(-1, keepdim=True).clamp(-1, 1))
    if float(omega.max()) < 1e-4:
        return F.normalize((1 - t) * a + t * b, dim=-1)
    return (torch.sin((1 - t) * omega) * a + torch.sin(t * omega) * b) / torch.sin(omega)


def examples(runner):
    args, model = runner.args, runner.model
    out = Path(args.output_dir)
    refs = [runner.reference(m) for m in (args.refs or (args.style_a, args.style_b))]
    styles = [name for name, _ in refs]
    rows = []
    for tag, guidance in [("default", runner.base_guidance)] + [(f"sg{g:g}", g) for g in args.sgs]:
        model.style_guidance = float(guidance)
        for style, window in refs:
            ctx = runner.context(window, args.num_samples, args.num_inference_steps)
            generated = model.sample(runner.noise(ctx, args.seed), ctx)
            names = [f"{style}_sample{i:02d}" for i in range(args.num_samples)]
            rows += [{"set": tag, "sg": guidance, **r} for r in runner.save(generated, out / tag, names, styles)]
    model.style_guidance = float(runner.base_guidance)
    if args.skip_interp or len(refs) != 2:
        write_rows(out / "summary.csv", rows)
        print(f"[saved] {out}")
        return
    # Interpolation A -> B, same noise for every t.
    ts = [round(i / (args.interp_steps - 1), 2) for i in range(args.interp_steps)]
    ctx_a = runner.context(refs[0][1], len(ts), args.num_inference_steps)
    ctx_b = runner.context(refs[1][1], len(ts), args.num_inference_steps)
    t = torch.tensor(ts, device=runner.device)[:, None]
    target = slerp(ctx_a.style, ctx_b.style, t)
    if model.uses_style_tokens:
        # Per-row mix weights are not supported by StyleTokens: one row at a time.
        generated = []
        for i, ti in enumerate(ts):
            row_ctx = runner.context(refs[0][1], 1, args.num_inference_steps)
            row_b = runner.context(refs[1][1], 1, args.num_inference_steps)
            vector = target[i:i + 1] if model.needs_style_vector else None
            cond = StyleTokens(row_ctx.conditioned_style.tokens, row_ctx.conditioned_style.mask,
                               row_b.conditioned_style.tokens, row_b.conditioned_style.mask, mix=float(ti),
                               vector=vector)
            row_ctx = type(row_ctx)(**{**row_ctx.__dict__, "conditioned_style": cond, "style": target[i:i + 1]})
            z = runner.noise(row_ctx, args.seed)
            generated.append(model.sample(z, row_ctx))
        generated = torch.cat(generated)
    else:
        ctx = type(ctx_a)(**{**ctx_a.__dict__, "style": target, "conditioned_style": target})
        z = runner.noise(type(ctx)(**{**ctx.__dict__, "z_shape": (1, *ctx.z_shape[1:])}), args.seed).repeat(len(ts), 1, 1, 1)
        generated = model.sample(z, ctx)
    names = [f"t{ti:.2f}" for ti in ts]
    rows += [{"set": "interp", "sg": runner.base_guidance, **r}
             for r in runner.save(generated, out / "interp", names, styles)]
    if args.gammas and getattr(model.denoiser, "cross_norm", False):
        base_gamma = model.denoiser.transformer.cross_norm_gamma
        for gamma in args.gammas:
            model.denoiser.set_cross_norm_gamma(gamma)
            for style, window in refs:
                ctx = runner.context(window, args.num_samples, args.num_inference_steps)
                generated = model.sample(runner.noise(ctx, args.seed), ctx)
                names = [f"{style}_sample{i:02d}" for i in range(args.num_samples)]
                rows += [{"set": f"gamma{gamma:g}", "sg": runner.base_guidance, **r}
                         for r in runner.save(generated, out / f"gamma{gamma:g}", names, styles)]
        model.denoiser.set_cross_norm_gamma(base_gamma)
    write_rows(out / "summary.csv", rows)
    print(f"[saved] {out}")


@torch.no_grad()
def sample_switching(model, z, ctx_a, ctx_b, weight_of_b):
    """Reverse DDIM where step i uses style B with weight ``weight_of_b(i, n)`` (0 = A, 1 = B)."""
    n = len(ctx_a.timesteps)
    for i, timestep in enumerate(tqdm(ctx_a.timesteps, desc="Reverse diffusion", leave=False)):
        w = float(weight_of_b(i, n))
        v_a = model.predict_v(z, timestep, ctx_a) if w < 1 else 0.0
        v_b = model.predict_v(z, timestep, ctx_b) if w > 0 else 0.0
        v = (1 - w) * v_a + w * v_b
        weight = model.style_guidance * model.style_guidance_schedule(i, n)
        if weight > 0:
            grad = 0.0
            if w < 1:
                grad = grad + (1 - w) * model.style_guidance_gradient(z, v, timestep, ctx_a)
            if w > 0:
                grad = grad + w * model.style_guidance_gradient(z, v, timestep, ctx_b)
            z = z - weight * grad
        z = ctx_a.scheduler.step(v, timestep, z).prev_sample
    return model.vae.decode(z) * ctx_a.motion_len_mask[..., None].float()


def switch(runner):
    args = runner.args
    out = Path(args.output_dir)
    (style_a, window_a), (style_b, window_b) = runner.reference(args.style_a), runner.reference(args.style_b)
    styles = [style_a, style_b]
    n = args.num_samples
    runs = []
    for steps in (10, 40, 50, 60, 80, 100):  # (a) alternate A/B every step
        runs.append((f"alternate_T{steps}", steps, lambda i, total: i % 2))
    for percent in (0, 10, 40, 50, 60, 80, 100):  # (b) A for the first T% of the steps, then B
        runs.append((f"switch_T{percent}", args.num_inference_steps,
                     lambda i, total, p=percent: 0.0 if i < math.ceil(p / 100 * total) else 1.0))
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):  # velocity-space blend (suggestion)
        runs.append((f"vblend_w{w:.2f}", args.num_inference_steps, lambda i, total, w=w: w))
    rows = []
    for tag, steps, weight in runs:
        ctx_a = runner.context(window_a, n, steps)
        ctx_b = runner.context(window_b, n, steps)
        generated = sample_switching(runner.model, runner.noise(ctx_a, args.seed), ctx_a, ctx_b, weight)
        result = runner.save(generated, out / tag, [f"sample{i:02d}" for i in range(n)], styles)
        rows += [{"run": tag, "ddim_steps": steps, **r} for r in result]
        mean = {s: np.mean([r[f"p_{s}"] for r in result]) for s in styles}
        print(f"{tag}: " + ", ".join(f"p({s})={v:.3f}" for s, v in mean.items()))
    write_rows(out / "summary.csv", rows)
    print(f"[saved] {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mode", choices=["examples", "switch"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint_path")
    parser.add_argument("--style_a", default="031871", help="Drunk")
    parser.add_argument("--style_b", default="030041", help="Aeroplane")
    parser.add_argument("--refs", nargs="*", help="Reference motion ids (instead of --style_a/--style_b)")
    parser.add_argument("--sgs", type=float, nargs="*", default=[16, 32, 64], help="Style-guidance sweep")
    parser.add_argument("--skip_interp", action="store_true")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--interp_steps", type=int, default=5)
    parser.add_argument("--length", type=int, default=120)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gammas", type=float, nargs="*", default=[],
                        help="Extra StyleMotif cross-norm gammas (S5 models) for the default references")
    args = parser.parse_args()
    runner = Runner(args)
    (examples if args.mode == "examples" else switch)(runner)


if __name__ == "__main__":
    main()
