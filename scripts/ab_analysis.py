"""A/B analysis (2026-12-10), evaluation only.

A: extended metrics on the SMooDi test protocol (every run uses the SAME cached test pairs and the
   same initial noise per batch, so runs are comparable item by item):
   - old metrics (SRA top-1/3/5, R-precision, FID, MM dist, diversity, foot skating)
   - style-FID: T2M-evaluator FID of the generated set vs the real 100STYLE reference clips of the
     same items (same style composition), and the mean per-style distance of embedding means
   - content vs neutral: the neutral SALAD sample (style off, no guidance) from the same noise;
     root xz trajectory error (m), foot-contact agreement, evaluator-embedding cosine
   - independent style readers (not the SRA classifier, not StyleMLP), nearest-centroid retrieval
     over the classifier's styles with centroids from 100STYLE clips outside the test list:
       hc_*     hand-crafted dynamics statistics (local joint position mean/std, root height,
                joint speed and acceleration mean/std, root speeds), z-scored
       mclip_*  MotionCLIP (263-dim, MCM-LDM checkpoint) mean embedding
   - jerk (m/s^3, mean over joints and valid frames)
   Real-data rows: real 100STYLE references and real HumanML3D content treated as "generated".
B: content-anchored sampling (no training):
   - sdedit t*: neutral clean latent re-noised to the step at fraction t* of the schedule
     (1.0 = start from pure noise = normal generation), then denoised with style + guidance
   - rootlock: RePaint-style, after every step the root part (latent part 0 = root + hips + lower
     spine, SALAD's 7-part pooling) is replaced by the neutral latent noised to the same step

    python scripts/ab_analysis.py eval --out <dir> [--runs name ...]
    python scripts/ab_analysis.py bvh  --out <dir> --runs name ...
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from salad.utils.motion_process import recover_from_ric  # noqa: E402
from salad.utils.word_vectorizer import WordVectorizer  # noqa: E402
from style_salad.config import load_config  # noqa: E402
from style_salad.data.style100 import Dataset100STYLE  # noqa: E402
from style_salad.evaluation.evaluators import (  # noqa: E402
    configured_classifier, configured_normalization, load_t2m_evaluators, renormalize, stats_paths,
)
from style_salad.evaluation.metrics import TestSetMetrics, fid, skating_ratio, topk_accuracy  # noqa: E402
from style_salad.evaluation.test_set import StyleTransferTestSet, collate  # noqa: E402
from style_salad.models.checkpoints import load_checkpoint  # noqa: E402
from style_salad.models.t2sm import Text2StylizedMotion  # noqa: E402
from style_salad.utils.random_state import set_seed  # noqa: E402

HTI = "/home/hti_2025/hti_2026"
CODE = f"{HTI}/style-salad-rewrite"
MODELS = {
    "T0": (f"{CODE}/configs/exp2_baseline.yaml", f"{CODE}/checkpoints/t2sm/exp2_baseline/epoch_0300.ckpt"),
    "S2": (f"{CODE}/configs/overnight2/s2_hybrid.yaml", f"{HTI}/overnight_2026-12-10/S2_hybrid_lora_xattn/checkpoints/epoch_0300.ckpt"),
    "S5": (f"{CODE}/configs/overnight2/s5_crossnorm.yaml", f"{HTI}/overnight_2026-12-10/S5_stylemotif_crossnorm/checkpoints/epoch_0300.ckpt"),
    "T5": (f"{CODE}/configs/overnight/t5_style_vae.yaml", f"{HTI}/overnight_2026-12-09/T5_style_vae_encoder/checkpoints/epoch_0300.ckpt"),
}
MCLIP_CFG = f"{HTI}/MCM-LDM/configs/motionclip_config/motionclip_params_263.yaml"
MCLIP_CKPT = f"{HTI}/MCM-LDM/checkpoints/motionclip_checkpoint/motionclip.pth.tar"
STEPS = 50


def run_specs():
    """name -> dict(model, sg, lam, mode, tstar, rootlock). Order = priority."""
    specs = {"real_100style_refs": dict(model="T0", mode="real_refs"),
             "real_humanml_content": dict(model="T0", mode="real_content"),
             "neutral_salad": dict(model="T0", mode="neutral")}

    def add(name, model, sg, lam=1.0, tstar=1.0, rootlock=False):
        specs[name] = dict(model=model, sg=sg, lam=lam, mode="style", tstar=tstar, rootlock=rootlock)

    base = [("T0_sg32", "T0", 32, 1.0), ("S2_l1_sg32", "S2", 32, 1.0), ("S2_l0.25_sg16", "S2", 16, 0.25)]
    for name, m, sg, lam in base:
        add(name, m, sg, lam)
    for t in (0.4, 0.6, 0.8):
        for name, m, sg, lam in base:
            add(f"{name}_sdedit{t}", m, sg, lam, tstar=t)
    for sg in (0, 16, 64):
        add(f"T0_sg{sg}", "T0", sg)
    add("S5_sg32", "S5", 32)
    add("T5_sg32", "T5", 32)
    for t in (1.0, 0.6):
        for name, m, sg, lam in base:
            add(f"{name}_rootlock" + ("" if t == 1.0 else f"_sdedit{t}"), m, sg, lam, tstar=t, rootlock=True)
    return specs


# ----------------------------------------------------------------------------- sampling

def noise_for(index, shape, device):
    g = torch.Generator().manual_seed(1000 + int(index))
    return torch.randn(shape, generator=g).to(device)


@torch.no_grad()
def sample(model, ctx, z_t, sg, style_weight=None, start=0, lock=None, noise=None):
    """DDIM from z_t at step ``start``; ``lock`` [B, T, 7, 32]: clean latent whose part 0 (root) is
    imposed after every step (noised to the next step)."""
    ts = ctx.timesteps
    n = len(ts)
    z = z_t
    for step in range(start, n):
        t = ts[step]
        v = model.predict_v(z, t, ctx, style_weight=style_weight)
        w = sg * model.style_guidance_schedule(step, n)
        if w > 0:
            z = z - w * model.style_guidance_gradient(z, v, t, ctx)
        z = ctx.scheduler.step(v, t, z).prev_sample
        if lock is not None:
            ref = lock if step + 1 == n else ctx.scheduler.add_noise(lock, noise, ts[step + 1].expand(len(z)))
            z = z.clone()
            z[:, :, 0] = ref[:, :, 0]
    return z


def start_latent(ctx, neutral, noise, tstar):
    """(start step, latent) for SDEdit at fraction t* (1.0 = pure noise)."""
    n = len(ctx.timesteps)
    s = int(round((1.0 - tstar) * n))
    if s <= 0:
        return 0, noise * ctx.scheduler.init_noise_sigma
    return s, ctx.scheduler.add_noise(neutral, noise, ctx.timesteps[s].expand(len(neutral)))


# ----------------------------------------------------------------------------- style readers

def masked_stats(x, mask):
    """x [B, F, C], mask [B, F] -> mean, std [B, C]."""
    m = mask[..., None].float()
    n = m.sum(1).clamp(min=1)
    mean = (x * m).sum(1) / n
    std = (((x - mean[:, None]) ** 2 * m).sum(1) / n + 1e-8).sqrt()
    return mean, std


def handcrafted(phys, lengths):
    """Physical 263-dim features [B, F, 263] -> dynamics statistics [B, 219]."""
    B, Fr, _ = phys.shape
    mask = torch.arange(Fr, device=phys.device)[None] < lengths[:, None]
    vel = phys[..., 193:259].reshape(B, Fr, 22, 3)
    speed = vel.norm(dim=-1)
    acc = (vel[:, 1:] - vel[:, :-1]).norm(dim=-1) * 20.0
    parts = [masked_stats(phys[..., 4:67], mask), masked_stats(phys[..., 3:4], mask),
             masked_stats(speed, mask), masked_stats(acc, mask[:, 1:]),
             masked_stats(torch.cat([phys[..., 1:3].norm(dim=-1, keepdim=True), phys[..., 0:1].abs()], -1), mask)]
    return torch.cat([t for pair in parts for t in pair], dim=1)


class MotionCLIPReader:
    def __init__(self, device):
        sys.path.insert(0, f"{HTI}/MCM-LDM")
        from mld.models.motionclip_263.models.architectures.transformer import Encoder_TRANSFORMER
        params = yaml.safe_load(open(MCLIP_CFG))
        self.encoder = Encoder_TRANSFORMER(**params)
        state = torch.load(MCLIP_CKPT, map_location="cpu")
        self.encoder.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
        self.encoder.eval().requires_grad_(False).to(device)
        self.device = device

    @torch.no_grad()
    def __call__(self, phys, lengths):
        x = phys.clone().float()
        x[..., :3] = 0.0
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        out = self.encoder({"x": x.permute(0, 2, 1).unsqueeze(2), "mask": mask,
                            "y": torch.zeros(len(x), dtype=torch.long, device=x.device)})
        return out["mu"]


class Readers:
    """Nearest-centroid style retrieval over the classifier's styles (centroids from 100STYLE clips
    outside the test list)."""

    def __init__(self, config, labels, device, cache):
        self.device = device
        self.mclip = MotionCLIPReader(device)
        if cache.exists():
            data = torch.load(cache)
        else:
            data = self._build(config, labels)
            torch.save(data, cache)
        self.hc_mean, self.hc_std = data["hc_mean"].to(device), data["hc_std"].to(device)
        self.hc_centroids = data["hc_centroids"].to(device)
        self.mc_centroids = data["mc_centroids"].to(device)
        self.ncls = len(self.hc_centroids)

    @torch.no_grad()
    def _build(self, config, labels):
        ds = Dataset100STYLE(config["dataset_style"])
        test = {line.strip() for line in open(config["eval_style_split_file"]) if line.strip()}
        label_of = labels.label_of_style()
        mean = torch.tensor(np.load(config["dataset_style"]["mean_path"]), dtype=torch.float32)
        std = torch.tensor(np.load(config["dataset_style"]["std_path"]), dtype=torch.float32)
        clips = [c for c in ds.items if c.motion_id not in test and c.style_name in label_of]
        hc, mc, lab = [], [], []
        for i in range(0, len(clips), 64):
            chunk = clips[i:i + 64]
            wins = [ds.centered_window(c)[0] for c in chunk]
            L = torch.tensor([len(w) for w in wins])
            x = torch.zeros(len(wins), int(L.max()), 263)
            for j, w in enumerate(wins):
                x[j, :len(w)] = w * std + mean
            x, L = x.to(self.device), L.to(self.device)
            hc.append(handcrafted(x, L).cpu())
            mc.append(F.normalize(self.mclip(x, L), dim=1).cpu())
            lab += [label_of[c.style_name] for c in chunk]
        hc, mc, lab = torch.cat(hc), torch.cat(mc), torch.tensor(lab)
        hc_mean, hc_std = hc.mean(0), hc.std(0) + 1e-6
        hz = F.normalize((hc - hc_mean) / hc_std, dim=1)
        n = len(labels.style_of_label)
        hc_c = torch.stack([F.normalize(hz[lab == k].mean(0), dim=0) for k in range(n)])
        mc_c = torch.stack([F.normalize(mc[lab == k].mean(0), dim=0) for k in range(n)])
        print(f"[readers] centroids from {len(lab)} non-test clips, {n} styles")
        return {"hc_mean": hc_mean, "hc_std": hc_std, "hc_centroids": hc_c, "mc_centroids": mc_c}

    @torch.no_grad()
    def embed(self, phys, lengths):
        hz = F.normalize((handcrafted(phys, lengths) - self.hc_mean) / self.hc_std, dim=1)
        mz = F.normalize(self.mclip(phys, lengths), dim=1)
        return hz, mz

    def hits(self, z, centroids, labels):
        top = (z @ centroids.T).topk(5, dim=1).indices
        hit = top == labels[:, None]
        return hit[:, 0].float(), hit.any(1).float()


# ----------------------------------------------------------------------------- evaluation

class Context:
    """Classifier, T2M evaluators, normalizations, readers and the cached test batches."""

    def __init__(self, out, device):
        self.device = device
        config = load_config(MODELS["T0"][0])
        self.config = config
        set_seed(config["random_seed"])
        self.classifier, self.labels = configured_classifier(config, device)
        self.classifier.train()  # SMooDi protocol: dropout active
        self.text_enc, self.motion_enc, self.move_enc = load_t2m_evaluators(device, config.get("t2m_evaluator_checkpoint_dir", "./checkpoints"))
        self.style_stats = configured_normalization(config, "style", device)
        self.t2m_stats = configured_normalization(config, "eval", device)
        self.batches = self._batches(out / "cache" / "test_batches.pt")
        self.readers = Readers(config, self.labels, device, out / "cache" / "reader_centroids.pt")
        self.neutral_path = out / "cache" / "neutral.pt"
        self.neutral = torch.load(self.neutral_path) if self.neutral_path.exists() else None

    def _batches(self, path):
        if path.exists():
            return torch.load(path)
        config = self.config
        mean_path, std_path = stats_paths(config, "style")
        set_seed(config["random_seed"])
        ts = StyleTransferTestSet(
            mean=np.load(mean_path), std=np.load(std_path),
            word_vectorizer=WordVectorizer(config.get("glove_dir", "./glove"), config.get("glove_vocab", "our_vab")),
            labels=self.labels,
            humanml_motion_dir=config["humanml_motion_dir"], humanml_text_dir=config["humanml_text_dir"],
            humanml_ids_file=config["eval_humanml_split_file"], style_motion_dir=config["style_motion_dir"],
            style_text_dir=config["style_text_dir"], style_ids_file=config["eval_style_split_file"])
        loader = torch.utils.data.DataLoader(ts, batch_size=32, shuffle=False, num_workers=4, drop_last=True,
                                             collate_fn=collate)
        batches = [b for b in loader]
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(batches, path)
        print(f"[cache] {len(batches)} test batches")
        return batches

    def evaluator_emb(self, motion_style_norm, lengths):
        """100STYLE-normalized motions -> T2M motion embeddings (input order kept)."""
        order = np.argsort(lengths.tolist())[::-1].copy()
        x = renormalize(motion_style_norm, self.style_stats, self.t2m_stats)[order]
        emb = self.motion_enc(self.move_enc(x[..., :-4]), torch.div(lengths[order], 4, rounding_mode="floor"))
        out = torch.empty_like(emb)
        out[torch.as_tensor(order, device=emb.device)] = emb
        return out


def load_model(spec, device):
    cfg, ck = MODELS[spec["model"]]
    config = load_config(cfg)
    model = Text2StylizedMotion.from_config(config["model"], device)
    load_checkpoint(model, ck)
    model.eval().requires_grad_(False)
    if spec.get("lam", 1.0) != 1.0:
        model.denoiser.set_style_scale(spec["lam"])
    return model


class Accumulator:
    def __init__(self):
        self.metrics = TestSetMetrics()
        self.cols = {k: [] for k in ("gen_emb", "ref_emb", "label", "root_err", "contact", "emb_cos", "jerk",
                                     "hc1", "hc5", "hc_cos", "mc1", "mc5", "mc_cos", "sra5")}

    def add(self, **kw):
        for k, v in kw.items():
            self.cols[k].append(v.detach().float().cpu())

    def result(self):
        c = {k: torch.cat(v) if v else None for k, v in self.cols.items()}
        m = {k: float(v) for k, v in self.metrics.compute().items()}
        gen, ref, lab = c["gen_emb"].numpy(), c["ref_emb"].numpy(), c["label"].long()
        m["style_FID"] = float(fid(ref.astype(np.float64), gen.astype(np.float64)))
        dists = []
        for k in lab.unique():
            sel = (lab == k).numpy()
            if sel.sum() >= 5:
                dists.append(np.linalg.norm(gen[sel].mean(0) - ref[sel].mean(0)))
        m["style_mean_dist"] = float(np.mean(dists))
        for k, name in (("root_err", "root_err_m"), ("contact", "contact_agree"), ("emb_cos", "emb_cos_neutral"),
                        ("jerk", "jerk"), ("hc1", "hc_top1"), ("hc5", "hc_top5"), ("hc_cos", "hc_cos_ref"),
                        ("mc1", "mclip_top1"), ("mc5", "mclip_top5"), ("mc_cos", "mclip_cos_ref")):
            m[name] = float(c[k].mean()) * (100.0 if name.endswith(("top1", "top5")) else 1.0) if c[k] is not None else float("nan")
        per_style = []
        for k in lab.unique().tolist():
            sel = lab == k
            per_style.append({"label": k, "n": int(sel.sum()), "SRA_5": float(c["sra5"][sel].mean() * 100),
                              "hc_top5": float(c["hc5"][sel].mean() * 100), "mclip_top5": float(c["mc5"][sel].mean() * 100)})
        return m, per_style


def physical_and_joints(ctx, motion_style_norm):
    phys = ctx.style_stats.to_physical(motion_style_norm)
    return phys, recover_from_ric(phys, 22)


def valid_mask(lengths, frames):
    return torch.arange(frames, device=lengths.device)[None] < lengths[:, None]


@torch.no_grad()
def evaluate_run(ctx, name, spec, out):
    dev = ctx.device
    acc = Accumulator()
    model = None if spec["mode"] in ("real_refs", "real_content") else load_model(spec, dev)
    neutral_cache = [] if spec["mode"] == "neutral" else None
    if spec["mode"] == "style" and ctx.neutral is None:
        raise RuntimeError("Run neutral_salad first (neutral cache missing).")
    seconds = 0.0
    batches = ctx.batches[:int(os.environ.get("AB_MAX_BATCHES", len(ctx.batches)))]
    for i, b in enumerate(batches):
        lengths = torch.as_tensor(b.lengths, device=dev)
        labels = b.labels.to(dev)
        refs_style = b.references.to(dev)
        ref_len = torch.as_tensor(b.reference_lengths, device=dev)
        content_style = b.motions.to(dev)
        text_emb = ctx.text_enc(b.word_embs.to(dev), b.pos_ohot.to(dev), b.text_lengths.to(dev))
        t0 = time.time()
        if spec["mode"] == "real_refs":
            gen_style, gen_len = refs_style, ref_len
        elif spec["mode"] == "real_content":
            gen_style, gen_len = content_style, lengths
        else:
            gen_len = lengths
            sctx = model.prepare_sampling(renormalize(refs_style, ctx.style_stats, ctx.t2m_stats), b.captions,
                                          lengths, ref_len, STEPS)
            noise = noise_for(i, sctx.z_shape, dev)
            if spec["mode"] == "neutral":
                z0 = sample(model, sctx, noise * sctx.scheduler.init_noise_sigma, 0.0, style_weight=0.0)
            else:
                neutral_z = ctx.neutral[i]["z0"].to(dev)
                start, z_start = start_latent(sctx, neutral_z, noise, spec["tstar"])
                z0 = sample(model, sctx, z_start, float(spec["sg"]), start=start,
                            lock=neutral_z if spec["rootlock"] else None, noise=noise)
            gen = model.vae.decode(z0) * sctx.motion_len_mask[..., None].float()
            gen_style = renormalize(gen, ctx.t2m_stats, ctx.style_stats)
            if neutral_cache is not None:
                neutral_cache.append({"z0": z0.cpu()})
        seconds += time.time() - t0
        frames = gen_style.shape[1]
        gmask = valid_mask(gen_len, frames)  # padding kept as in the original protocol
        logits = ctx.classifier(gen_style)
        phys, joints = physical_and_joints(ctx, gen_style)
        # old protocol (evaluator embeddings in the sorted order of the content lengths)
        order = np.argsort(lengths.tolist())[::-1].copy()
        gen_emb_sorted = ctx.evaluator_emb(gen_style, gen_len)[order]
        real_emb = ctx.evaluator_emb(content_style, lengths)
        acc.metrics.update(text_emb[order].cpu(), gen_emb_sorted.cpu(), real_emb[order].cpu(), logits.cpu(),
                           labels.cpu(), joints.cpu(), time.time() - t0)
        gen_emb = ctx.evaluator_emb(gen_style, gen_len)
        ref_emb = ctx.evaluator_emb(refs_style, ref_len)
        # content vs neutral
        if spec["mode"] in ("style", "neutral"):
            if spec["mode"] == "neutral":
                ctx_neutral_style = gen_style
            else:
                nz = ctx.neutral[i]["z0"].to(dev)
                n_gen = model.vae.decode(nz) * sctx.motion_len_mask[..., None].float()
                ctx_neutral_style = renormalize(n_gen, ctx.t2m_stats, ctx.style_stats)
            n_phys, n_joints = physical_and_joints(ctx, ctx_neutral_style)
            m = gmask.float()
            root_err = ((joints[:, :, 0, [0, 2]] - n_joints[:, :, 0, [0, 2]]).norm(dim=-1) * m).sum(1) / m.sum(1)
            contact = (((phys[..., 259:263] > 0.5) == (n_phys[..., 259:263] > 0.5)).float().mean(-1) * m).sum(1) / m.sum(1)
            emb_cos = F.cosine_similarity(gen_emb, ctx.evaluator_emb(ctx_neutral_style, gen_len), dim=1)
            acc.add(root_err=root_err, contact=contact, emb_cos=emb_cos)
        jm = valid_mask(gen_len - 3, frames - 3).float()
        jerk = ((joints[:, 3:] - 3 * joints[:, 2:-1] + 3 * joints[:, 1:-2] - joints[:, :-3]).norm(dim=-1).mean(-1)
                * 20.0 ** 3 * jm).sum(1) / jm.sum(1).clamp(min=1)
        hz, mz = ctx.readers.embed(phys, gen_len)
        r_phys, _ = physical_and_joints(ctx, refs_style)
        rhz, rmz = ctx.readers.embed(r_phys, ref_len)
        hc1, hc5 = ctx.readers.hits(hz, ctx.readers.hc_centroids, labels)
        mc1, mc5 = ctx.readers.hits(mz, ctx.readers.mc_centroids, labels)
        sra5 = (logits.topk(5, dim=1).indices == labels[:, None]).any(1).float()
        acc.add(gen_emb=gen_emb, ref_emb=ref_emb, label=labels, jerk=jerk, hc1=hc1, hc5=hc5,
                hc_cos=(hz * rhz).sum(1), mc1=mc1, mc5=mc5, mc_cos=(mz * rmz).sum(1), sra5=sra5)
        if i % 20 == 0:
            print(f"[{name}] batch {i}/{len(batches)}", flush=True)
    if neutral_cache is not None:
        torch.save(neutral_cache, ctx.neutral_path)
        ctx.neutral = neutral_cache
    metrics, per_style = acc.result()
    if spec["mode"] in ("real_refs", "real_content"):
        for k in ("R_precision_top_1", "R_precision_top_2", "R_precision_top_3", "Matching_score"):
            metrics[k] = float("nan")  # captions belong to the HumanML3D content, not to these clips
    metrics["gen_seconds_per_batch"] = seconds / len(batches)
    row = {"run": name, **{k: spec.get(k, "") for k in ("model", "mode", "sg", "lam", "tstar", "rootlock")}, **metrics}
    append(out / "AB_metrics.csv", row)
    style_of = ctx.labels.style_of_label
    for r in per_style:
        append(out / "AB_per_style.csv", {"run": name, "style": style_of[r["label"]], **r})
    print(f"[{name}] " + " ".join(f"{k}={metrics[k]:.3f}" for k in ("SRA_5", "R_precision_top_3", "FID", "style_FID",
                                                                     "hc_top5", "mclip_top5", "root_err_m")))
    del model
    torch.cuda.empty_cache()


def append(path, row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def done_runs(out):
    path = out / "AB_metrics.csv"
    if not path.exists():
        return set()
    return {r["run"] for r in csv.DictReader(path.open())}


# ----------------------------------------------------------------------------- BVH examples

PROMPTS = {"walk": "a person walks forward", "jump": "a person jumps up and down",
           "wave": "a person waves with the right hand"}
REFS = {"Drunk": "031871", "Aeroplane": "030041", "Chicken": "031231"}


@torch.no_grad()
def bvh_examples(out, names, device, seed=7, n=3, length=120):
    from style_salad.utils.render import export_bvh
    from style_salad.evaluation.evaluators import FeatureNormalization
    specs = run_specs()
    rows = []
    for name in names:
        spec = specs[name]
        model = load_model(spec, device)
        config = load_config(MODELS[spec["model"]][0])
        ds = Dataset100STYLE(config["dataset_style"])
        stats = FeatureNormalization(config["dataset_style"]["mean_path"], config["dataset_style"]["std_path"], device)
        for style, mid in REFS.items():
            window, _ = ds.centered_window(ds.items[ds.index_of(mid)])
            for pkey, prompt in PROMPTS.items():
                refs = window[None].to(device).repeat(n, 1, 1)
                lengths = torch.full((n,), length, device=device)
                sctx = model.prepare_sampling(refs, [prompt] * n, lengths,
                                              torch.full((n,), len(window), device=device), STEPS)
                g = torch.Generator().manual_seed(seed)
                noise = torch.randn(sctx.z_shape, generator=g).to(device)
                neutral = sample(model, sctx, noise, 0.0, style_weight=0.0)
                if spec["mode"] == "neutral":
                    z0 = neutral
                else:
                    start, z_start = start_latent(sctx, neutral, noise, spec["tstar"])
                    z0 = sample(model, sctx, z_start, float(spec["sg"]), start=start,
                                lock=neutral if spec["rootlock"] else None, noise=noise)
                gen = model.vae.decode(z0)
                joints = recover_from_ric(stats.to_physical(gen), 22).cpu().numpy()
                folder = out / "bvh" / name / pkey
                folder.mkdir(parents=True, exist_ok=True)
                for k in range(n):
                    export_bvh(joints[k], folder / f"{style}_sample{k:02d}.bvh")
                    rows.append({"run": name, "prompt": prompt, "style": style, "ref": mid, "sample": k,
                                 "seed": seed, "noise_row": k, "file": f"{name}/{pkey}/{style}_sample{k:02d}.bvh"})
        del model
        torch.cuda.empty_cache()
    with (out / "bvh" / "examples.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[saved] {out / 'bvh'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["eval", "bvh"])
    p.add_argument("--out", required=True)
    p.add_argument("--runs", nargs="*")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    if a.mode == "bvh":
        bvh_examples(out, a.runs, device)
        return
    ctx = Context(out, device)
    specs = run_specs()
    for name in (a.runs or list(specs)):
        if name in done_runs(out):
            print(f"[skip] {name}")
            continue
        set_seed(42)
        evaluate_run(ctx, name, specs[name], out)


if __name__ == "__main__":
    main()
