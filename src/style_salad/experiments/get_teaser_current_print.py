import argparse
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

from style_salad.data.dataset import Dataset100STYLE
from style_salad.models.t2sm import Text2StylizedMotion
from style_salad.utils.motion import recover_from_ric
from mld.data.humanml.utils.plot_script import plot_3d_motion


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reset_dir(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)


def slug(s: str, maxlen: int = 80) -> str:
    s = "".join(c if (c.isalnum() or c in " _-.,()[]{}") else "_" for c in s.strip())
    s = "_".join(s.split())
    return (s[:maxlen]).rstrip("_")


def load_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config file (YAML)")
    parser.add_argument("--ref_motion_id", type=str, required=True, help="Reference motion ID")
    parser.add_argument("--caption", type=str, default=None, help="Caption text for generation")
    parser.add_argument("--num_samples", type=int, default=8, help="Total outputs including the reference slot")
    parser.add_argument("--output_length", type=int, default=68, help="Generated output length")
    parser.add_argument("--seed", type=int, default=None, help="Override config random_seed for this sampling run.")
    parser.add_argument("--text_weight", type=float, default=None, help="Override classifier-free text guidance weight.")
    parser.add_argument("--style_weight", type=float, default=None, help="Override classifier-free style guidance weight. Use 0 for text-only.")
    parser.add_argument("--style_guidance", type=float, default=None, help="Override gradient style guidance. Use 0 for text-only.")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Reverse diffusion steps for sampling.")
    parser.add_argument("--output_tag", type=str, default=None, help="Optional folder tag inserted under the run result folder.")
    parser.add_argument("--output_dir", type=str, default=None, help="Exact output directory for this run. Overrides the default folder layout.")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    with cfg_path.open("r") as f:
        config = yaml.safe_load(f)

    parts = cfg_path.parts
    if "configs" in parts:
        i = parts.index("configs")
        run_name = str(Path(*parts[i + 1:]).with_suffix("")).replace("\\", "/")
    else:
        run_name = cfg_path.stem

    config["run_name"] = run_name
    config["result_dir"] = os.path.join(config["result_dir"], os.path.basename(run_name))
    config["checkpoint_dir"] = os.path.join(config["checkpoint_dir"], run_name)

    if args.seed is not None:
        config["random_seed"] = int(args.seed)

    model_cfg = config.setdefault("model", {})
    for key in ("text_weight", "style_weight", "style_guidance"):
        value = getattr(args, key)
        if value is not None:
            model_cfg[key] = float(value)

    config["_cli"] = {
        "ref_motion_id": str(args.ref_motion_id),
        "caption": args.caption,
        "num_samples": int(args.num_samples),
        "output_length": int(args.output_length),
        "num_inference_steps": int(args.num_inference_steps),
        "output_tag": args.output_tag,
        "output_dir": args.output_dir,
        "seed": int(config["random_seed"]),
    }
    return config


def load_model(config, device):
    model = Text2StylizedMotion(config["model"]).to(device)
    ckpt_path = config.get("checkpoint_path")
    if ckpt_path is None:
        ckpt_path = os.path.join(config["checkpoint_dir"], config.get("checkpoint_name", "latest.ckpt"))
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Missing Style-SALAD checkpoint: {ckpt_path}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device), strict=False)
    model.eval()
    return model


def find_index_by_motion_id(ds_style, motion_id: str) -> int:
    motion_id = str(motion_id)
    for i, item in enumerate(ds_style.items):
        if str(item["motion_id"]) == motion_id:
            return i
    raise ValueError(f"motion_id='{motion_id}' not found in dataset.")


def get_eval_window(ds_style, idx: int):
    meta = ds_style.items[idx]
    motion = ds_style.motion_cache[meta["motion_id"]]
    total_frames = int(motion.shape[0])
    feat_dim = int(motion.shape[1])

    unit = ds_style.unit_length
    if unit <= 0:
        motion_length = total_frames
    else:
        motion_length = max(1, total_frames // unit) * unit

    if ds_style.max_frames is not None:
        motion_length = min(motion_length, ds_style.max_frames)
    motion_length = max(1, min(motion_length, total_frames))

    start = max(0, (total_frames - motion_length) // 2)
    window = motion[start:start + motion_length]

    if ds_style.max_frames is not None and motion_length < ds_style.max_frames:
        pad = torch.zeros(ds_style.max_frames - motion_length, feat_dim, dtype=window.dtype)
        window = torch.cat([window, pad], dim=0)

    content_key = ds_style.idx_to_content[meta["content_idx"]]
    caption = ds_style.content_prompts[content_key]
    return caption, window, motion_length, int(meta["style_idx"])


def build_output_dir(config, caption):
    explicit_output_dir = config.get("_cli", {}).get("output_dir")
    if explicit_output_dir:
        return explicit_output_dir

    style_weight = config["model"].get("style_weight", None)
    style_guidance = config["model"].get("style_guidance", None)

    def fmt_tag(prefix: str, value) -> str:
        if isinstance(value, bool):
            return f"{prefix}{int(value)}"
        try:
            return f"{prefix}{str(float(value)).replace('.', 'p')}"
        except (TypeError, ValueError):
            return f"{prefix}{str(value)}"

    tag_parts = []
    if style_weight is not None:
        tag_parts.append(fmt_tag("w", style_weight))
    if style_guidance is not None:
        tag_parts.append(fmt_tag("g", style_guidance))

    style_tag = "_".join(tag_parts) if tag_parts else "default"
    parts = [config["result_dir"]]
    output_tag = config.get("_cli", {}).get("output_tag")
    if output_tag:
        parts.append(slug(str(output_tag), maxlen=80))
    parts.extend([
        config["_cli"]["ref_motion_id"],
        style_tag,
        slug(caption),
    ])
    return os.path.join(*parts)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_config()
    set_seed(config["random_seed"])

    model = load_model(config, device)
    style_cfg = config["dataset_style"]
    ds_style = Dataset100STYLE(style_cfg)

    ref_i = find_index_by_motion_id(ds_style, config["_cli"]["ref_motion_id"])
    default_caption, window, motion_length, _ = get_eval_window(ds_style, ref_i)

    caption = config["_cli"]["caption"] if config["_cli"]["caption"] is not None else default_caption
    output_dir = build_output_dir(config, caption)
    reset_dir(output_dir)

    num_samples = config["_cli"]["num_samples"]
    output_length = config["_cli"]["output_length"]

    motions = window[:motion_length].unsqueeze(0).to(device)
    style_lengths = torch.tensor([motion_length], dtype=torch.long, device=device)

    motions = motions.repeat(num_samples, 1, 1)
    style_lengths = style_lengths.repeat(num_samples)
    captions = [caption] * num_samples
    gen_lengths = torch.full((num_samples,), output_length, dtype=torch.long, device=device)

    generation_guidance = {"num_inference_steps": config["_cli"]["num_inference_steps"]}
    stylized, captions_out = model.generate(motions, captions, gen_lengths, style_lengths, guidance=generation_guidance)
    print("### Generate returned motion:", stylized.shape, "| first 6:", stylized[0, 0, :6].detach().cpu().tolist())
    # torch.Size([B, F, 263]) | first 6: [v0, ..., v5]; B: amostras geradas; F: frames de saída; 263: features ainda normalizadas; first 6: seis features do primeiro frame da primeira amostra.

    mean = torch.tensor(np.load(style_cfg["mean_path"]), dtype=torch.float32, device=device)
    std = torch.tensor(np.load(style_cfg["std_path"]), dtype=torch.float32, device=device)
    print("### Normalization mean / std:", mean.shape, std.shape)
    # torch.Size([263]) torch.Size([263]); mean: média de cada feature; std: desvio padrão de cada feature; ambos são carregados dos caminhos definidos no YAML.

    stylized = stylized * std + mean
    reference = motions * std + mean
    print("### Denormalized generated motion:", stylized.shape, "| first 6:", stylized[0, 0, :6].detach().cpu().tolist())
    # torch.Size([B, F, 263]) | first 6: [v0, ..., v5]; B: amostras; F: frames de saída; 263: features na escala original após x_norm*std+mean; ainda não são posições XYZ de 22 juntas.
    print("### Denormalized reference motion:", reference.shape, "| first 6:", reference[0, 0, :6].detach().cpu().tolist())
    # torch.Size([B, F_ref, 263]) | first 6: [v0, ..., v5]; B: cópias da referência; F_ref: frames da referência; 263: features reais na escala original, prontas para reconstrução das juntas.

    joints_stylized = recover_from_ric(stylized, 22).detach().cpu().numpy()
    joints_reference = recover_from_ric(reference, 22).detach().cpu().numpy()
    print("### Generated joints after recover_from_ric:", joints_stylized.shape, "| first joint:", joints_stylized[0, 0, 0].tolist())
    # (B, F, 22, 3) | first joint: [x, y, z]; B: amostras; F: frames; 22: juntas; 3: coordenadas XYZ; first joint: raiz no primeiro frame da primeira amostra; o resultado já é um array NumPy na CPU.
    print("### Reference joints after recover_from_ric:", joints_reference.shape, "| first joint:", joints_reference[0, 0, 0].tolist())
    # (B, F_ref, 22, 3) | first joint: [x, y, z]; B: cópias da referência; F_ref: frames da referência; 22: juntas; 3: coordenadas XYZ reconstruídas a partir das features reais.

    kinematic_tree = [
        [0, 2, 5, 8, 11],
        [0, 1, 4, 7, 10],
        [0, 3, 6, 9, 12, 15],
        [9, 14, 17, 19, 21],
        [9, 13, 16, 18, 20],
    ]

    ref_length = int(gen_lengths[0].item())
    xyz_ref = joints_reference[0][:ref_length].astype(np.float32)
    print("### Reference frames selected for output:", xyz_ref.shape)
    # (F, 22, 3); F: frames selecionados da referência para a saída; 22: juntas; 3: coordenadas XYZ; a amostra de índice 0 será a referência.
    ref_path = os.path.join(output_dir, "sample00_rep00.mp4")
    plot_3d_motion(ref_path, kinematic_tree, xyz_ref, title="", dataset="humanml", fps=20)
    print("### Reference MP4 saved:", ref_path, "| fps:", 20)
    # <output_dir>/sample00_rep00.mp4 | fps: 20; MP4 saved: vídeo da referência salvo; fps: frames por segundo; os ajustes visuais do plot não alteram o array salvo em results.npy.

    lengths = gen_lengths.detach().cpu().numpy().astype(int)
    num_repetitions = 1
    max_length = int(lengths.max())
    all_motions = np.zeros((num_samples, 22, 3, max_length), dtype=np.float32)
    all_lengths = lengths.astype(np.int32)
    all_text = ["[REF]"] + [str(captions_out[i]) for i in range(1, num_samples)]

    all_motions[0, :, :, :ref_length] = np.transpose(xyz_ref, (1, 2, 0))
    all_lengths[0] = ref_length

    for sample_i in range(1, num_samples):
        sample_length = int(all_lengths[sample_i])
        xyz_gen = joints_stylized[sample_i][:sample_length].astype(np.float32)
        all_motions[sample_i, :, :, :sample_length] = np.transpose(xyz_gen, (1, 2, 0))
        if sample_i == 1:
            print("### Generated sample before / after transpose:", xyz_gen.shape, all_motions[sample_i, :, :, :sample_length].shape)
            # (F, 22, 3) (22, 3, F); F: frames válidos; 22: juntas; 3: coordenadas XYZ; transpose: troca somente a ordem dos eixos para o formato de armazenamento.

        gen_path = os.path.join(output_dir, f"sample{sample_i:02d}_rep00.mp4")
        plot_3d_motion(gen_path, kinematic_tree, xyz_gen, title="", dataset="humanml", fps=20)
        if sample_i == 1:
            print("### First generated MP4 saved:", gen_path, "| fps:", 20)
            # <output_dir>/sample01_rep00.mp4 | fps: 20; First generated MP4: vídeo da primeira geração salva; fps: frames por segundo; as demais gerações seguem o mesmo formato.

    print("### results.npy motion:", all_motions.shape, "| first joint:", all_motions[0, 0, :, 0].tolist())
    # (N, 22, 3, F_max) | first joint: [x, y, z]; N: total de amostras, incluindo a referência no índice 0; 22: juntas; 3: XYZ; F_max: máximo de frames; first joint: raiz da referência no primeiro frame.
    print("### results.npy text:", all_text[:2], "| total:", len(all_text))
    # ['[REF]', 'caption'] | total: N; text: rótulo da referência e caption da primeira geração; total: quantidade total de rótulos, um por amostra.
    print("### results.npy lengths:", all_lengths.shape, "| first 8:", all_lengths[:8].tolist())
    # (N,) | first 8: [F0, ...]; N: total de amostras; lengths: número de frames válidos por amostra; first 8: até oito comprimentos.
    print("### results.npy num_samples / num_repetitions:", num_samples, num_repetitions)
    # N 1; num_samples: total de amostras salvas, sendo uma referência e N-1 gerações; num_repetitions: uma repetição neste script.

    np.save(
        os.path.join(output_dir, "results.npy"),
        {
            "motion": all_motions, # base ref and output
            "text": all_text, #--cation
            "lengths": all_lengths, #--output-length
            "num_samples": num_samples, # --num_samples
            "num_repetitions": num_repetitions, #1 fixed
        },
    )
    print("### results.npy saved:", os.path.join(output_dir, "results.npy"))
    # <output_dir>/results.npy; saved: arquivo gravado com um dicionário contendo motion, text, lengths, num_samples e num_repetitions; motion contém posições XYZ, não as 263 features.

    metadata = {
        "caption": caption,
        "ref_motion_id": config["_cli"]["ref_motion_id"],
        "seed": config["_cli"]["seed"],
        "num_samples": num_samples,
        "output_length": output_length,
        "num_inference_steps": config["_cli"]["num_inference_steps"],
        "text_weight": float(config["model"].get("text_weight", 0.0)),
        "style_weight": float(config["model"].get("style_weight", 0.0)),
        "style_guidance": float(config["model"].get("style_guidance", 0.0)),
        "checkpoint": config.get("checkpoint_path") or os.path.join(config["checkpoint_dir"], config.get("checkpoint_name", "latest.ckpt")),
        "output_dir": output_dir,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")

    print(f"[saved] {output_dir}")


if __name__ == "__main__":
    main()
