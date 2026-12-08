"""Experiment YAML files: loading, run names and checkpoint paths."""
import os
from pathlib import Path

import yaml


def run_name_from_path(config_path):
    """configs/exp2_baseline.yaml -> "exp2_baseline"; configs/old/ours.yaml -> "old/ours"."""
    path = Path(config_path).resolve()
    if "configs" in path.parts:
        below_configs = path.parts[path.parts.index("configs") + 1:]
        return str(Path(*below_configs).with_suffix("")).replace("\\", "/")
    return path.stem


def load_config(config_path, flat_result_dir=False):
    """Read a YAML config and append the run name to ``result_dir`` and ``checkpoint_dir``.

    Generation uses ``flat_result_dir=True``: results go to ``result_dir/<last part of the run name>``.
    """
    with Path(config_path).resolve().open("r") as f:
        config = yaml.safe_load(f)
    run_name = run_name_from_path(config_path)
    config["run_name"] = run_name
    config["result_dir"] = os.path.join(config["result_dir"],
                                        os.path.basename(run_name) if flat_result_dir else run_name)
    config["checkpoint_dir"] = os.path.join(config["checkpoint_dir"], run_name)
    return config


def checkpoint_path(config):
    """``checkpoint_path`` if given, else ``checkpoint_dir/checkpoint_name`` (default latest.ckpt)."""
    return config.get("checkpoint_path") or os.path.join(
        config["checkpoint_dir"], config.get("checkpoint_name", "latest.ckpt"))


def set_alpha(config, alpha):
    """Apply a ``--alpha`` command-line override (loss-conditional models only)."""
    if alpha is None:
        return
    conditional = config["model"].get("loss_conditional", {})
    if not conditional.get("enabled", False):
        raise ValueError("--alpha requires a config with model.loss_conditional.enabled: true.")
    conditional["inference_alpha"] = alpha


def add_style_guidance_schedule_arguments(parser):
    """Command-line options for ``model.style_guidance_schedule`` (see models.t2sm.GuidanceSchedule)."""
    parser.add_argument("--style_guidance_start", type=float,
                        help="First step fraction with style guidance (0 = first, noisiest step)")
    parser.add_argument("--style_guidance_end", type=float, help="Last step fraction with style guidance (1 = last step)")
    parser.add_argument("--style_guidance_schedule",
                        choices=["constant", "linear_ramp", "linear_decay", "cosine_ramp", "cosine_decay", "bell"],
                        help="Shape of the style-guidance weight inside its window")


def set_style_guidance_schedule(config, args):
    """Apply the options of ``add_style_guidance_schedule_arguments`` to ``config["model"]``."""
    overrides = {"start_frac": args.style_guidance_start, "end_frac": args.style_guidance_end,
                 "schedule": args.style_guidance_schedule}
    overrides = {key: value for key, value in overrides.items() if value is not None}
    if overrides:
        schedule = dict(config["model"].get("style_guidance_schedule") or {})
        schedule.update(overrides)
        config["model"]["style_guidance_schedule"] = schedule
