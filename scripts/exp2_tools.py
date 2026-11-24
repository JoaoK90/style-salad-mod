#!/usr/bin/env python
"""Experiment 2 tools (HTI, 2026-11-20), called by scripts/run_exp2.sh.

  python scripts/exp2_tools.py check-configs
  python scripts/exp2_tools.py prune-latest <latest.ckpt> <epoch_XXXX.ckpt>
  python scripts/exp2_tools.py summary

Run from the style-salad root. The summary goes to artifacts/evaluation/exp2_summary.md,
exp2_summary.csv and exp2_epoch_eval.png.
"""
import csv
import math
import re
import sys
from pathlib import Path

import yaml

BASELINE = "exp2_baseline"
INFERENCE_ONLY = ["exp2_tw12-5", "exp2_sw5", "exp2_sg0"]
LOSS_WEIGHT = ["exp2_lstyle0-5", "exp2_lstyle2", "exp2_supcon0", "exp2_supcon4"]
SWEEPS = INFERENCE_ONLY + LOSS_WEIGHT
CONDITIONAL = "exp2_conditional"
ALPHAS = ["0", "0.25", "0.5", "0.75", "1"]
EVAL_DIR = Path("artifacts/evaluation")

# The only allowed difference of each run from the baseline (besides run_name and epochs).
EXPECTED = {
    "exp2_tw12-5": {"model.text_weight": 12.5},
    "exp2_sw5": {"model.style_weight": 5},
    "exp2_sg0": {"model.style_guidance": 0},
    "exp2_lstyle0-5": {"loss.style.weight": 0.5},
    "exp2_lstyle2": {"loss.style.weight": 2},
    "exp2_supcon0": {"loss.supcon.weight": 0},
    "exp2_supcon4": {"loss.supcon.weight": 4},
    CONDITIONAL: {
        "lr": 1e-05,
        "model.style_guidance": 0,
        "init_checkpoint": "checkpoints/t2sm/exp2_baseline/epoch_0150.ckpt",
        "model.loss_conditional.enabled": True,
        "model.loss_conditional.alpha_min": 0.0,
        "model.loss_conditional.alpha_max": 1.0,
        "model.loss_conditional.eval_alpha": 0.5,
        "model.loss_conditional.inference_alpha": 0.5,
        "model.loss_conditional.hidden_dim": 64,
        "loss.conditional_style.weight": 1.0,
        "loss.conditional_style.normalize": True,
        "loss.conditional_content.weight": 1.0,
        "loss.conditional_content.normalize": True,
    },
}
BASELINE_VALUES = {
    "epochs": 300, "save_every": 150, "checkpoint_name": "epoch_0150.ckpt", "lr": 0.0001,
    "sampler.batch_size": 64, "sampler.samples_per_style": 4,
    "model.text_weight": 7.5, "model.style_weight": 1.5, "model.style_guidance": 0.75,
    "loss.style.weight": 1.0, "loss.supcon.weight": 1.0, "loss.supcon.temperature": 0.07,
    "validation.enabled": True, "epoch_eval.enabled": True,
}

# Paper Table 1 and Table 3 (b) (100 styles).
PAPER_ROWS = [
    ("Paper: Ours (Tab. 1)", {"SRA_5": 76.034, "R_precision_top_3": 0.721, "Matching_score": 3.519,
                              "FID": 1.138, "skate_ratio": 0.086}),
    ("Paper: w/o style guidance (Tab. 1)", {"SRA_5": 56.336, "R_precision_top_3": 0.738,
                                            "Matching_score": 3.379, "FID": 0.617, "skate_ratio": 0.071}),
    ("Paper: w/o L_supcon (Tab. 3b)", {"SRA_5": 77.888, "R_precision_top_3": 0.722,
                                       "Matching_score": 3.589, "FID": 1.454, "skate_ratio": 0.093}),
]
TEST_COLUMNS = [("SRA_5", "SRA top-5"), ("SRA", "SRA top-1"), ("R_precision_top_3", "R-prec top-3"),
                ("Matching_score", "MM dist"), ("FID", "FID"), ("skate_ratio", "FSR"),
                ("gt_R_precision_top_3", "GT R-prec top-3")]


def flatten(tree, prefix=""):
    flat = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def load_config(run):
    return flatten(yaml.safe_load(Path(f"configs/{run}.yaml").read_text()))


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
    return a == b


def check_configs():
    errors = []
    base = load_config(BASELINE)
    for key, value in BASELINE_VALUES.items():
        if not same(base.get(key), value):
            errors.append(f"{BASELINE}: {key} = {base.get(key)!r}, expected {value!r}")
    print(f"{BASELINE}: paper values, 300 epochs, checkpoints at 150 and 300")
    for run in SWEEPS + [CONDITIONAL]:
        cfg = load_config(run)
        diffs = {k for k in set(base) | set(cfg) if not same(base.get(k), cfg.get(k))}
        allowed = {"run_name", "epochs"} | set(EXPECTED[run])
        unexpected = diffs - allowed
        if unexpected:
            errors.append(f"{run}: unexpected differences {sorted(unexpected)}")
        for key, value in EXPECTED[run].items():
            if not same(cfg.get(key), value):
                errors.append(f"{run}: {key} = {cfg.get(key)!r}, expected {value!r}")
        if cfg.get("run_name") != run or cfg.get("epochs") != 150:
            errors.append(f"{run}: wrong run_name/epochs")
        changes = ", ".join(f"{k}: {base.get(k)!r} -> {cfg.get(k)!r}"
                            for k in sorted(diffs - {"run_name", "epochs"}))
        print(f"{run}: {changes}")
    if errors:
        print("\nERRORS:\n  " + "\n  ".join(errors))
        sys.exit(1)
    print("Configs OK: each run differs from the baseline only in the tested parameter.")


def load_state(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def prune_latest(latest, final):
    latest, final = Path(latest), Path(final)
    if not latest.exists():
        print(f"[prune] {latest} does not exist; nothing to do")
        return
    import torch
    a, b = load_state(latest), load_state(final)
    if a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a):
        latest.unlink()
        print(f"[prune] {latest} was identical to {final.name}; removed")
    else:
        print(f"[prune] WARNING: {latest} differs from {final.name}; kept")


# ---------------------------------------------------------------- summary
def read_last_row(path):
    path = Path(path)
    if not path.exists():
        return None
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[-1] if rows else None


def fmt(value, digits=3):
    if value is None or value == "":
        return "—"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{value:.{digits}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def test_rows():
    rows = [(label, values, "paper") for label, values in PAPER_ROWS]
    entries = [("Baseline @150", "exp2_baseline_ep0150.csv"),
               ("Baseline @300", "exp2_baseline_ep0300.csv")]
    entries += [(f"Baseline @150 evaluated as {r[5:]}", f"exp2_baseline_ep0150_as_{r[5:]}.csv")
                for r in INFERENCE_ONLY]
    # Extra baseline evaluations with another style_weight: exp2_baseline_ep0150_sw1-7.csv etc.
    extras = []
    for path in EVAL_DIR.glob("exp2_baseline_ep*_sw*.csv"):
        match = re.fullmatch(r"exp2_baseline_ep(\d+)_sw([\d-]+)\.csv", path.name)
        if match:
            weight = float(match[2].replace("-", "."))
            extras.append((int(match[1]), weight, f"Baseline @{int(match[1])}, SW {weight:g}", path.name))
    entries += [(label, name) for _, _, label, name in sorted(extras)]
    entries += [(f"{r} @150", f"{r}_ep0150.csv") for r in SWEEPS]
    entries += [(f"{CONDITIONAL} @150, α={a}", f"exp2_conditional_ep0150_alpha{a}.csv") for a in ALPHAS]
    for label, name in entries:
        row = read_last_row(EVAL_DIR / name)
        if row is not None:
            rows.append((label, row, name))
    return rows


def epoch_eval_rows():
    out = []
    for run in [BASELINE] + SWEEPS + [CONDITIONAL]:
        path = Path("outputs") / run / "epoch_eval" / "metrics.csv"
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            data = {int(r["epoch"]): (float(r["SRA"]), float(r["FID"])) for r in csv.DictReader(handle)}
        for end in (150, 300):
            window = [data[e] for e in range(end - 9, end + 1) if e in data]
            if end in data and window:
                out.append((run, end, data[end][0], data[end][1],
                            sum(w[0] for w in window) / len(window),
                            sum(w[1] for w in window) / len(window)))
    return out


def val_loss_rows():
    out = []
    for run in [BASELINE] + SWEEPS + [CONDITIONAL]:
        path = Path("outputs") / run / "validation" / "loss_history.csv"
        if not path.exists():
            continue
        with path.open(newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if r["phase"] == "val"]
        for end in (150, 300):
            values = {r["loss"]: float(r["raw"]) for r in rows if int(r["epoch"]) == end}
            if values:
                out.append((run, end, values))
    return out


def weight_rows():
    ref_path = Path(f"checkpoints/t2sm/{BASELINE}/epoch_0150.ckpt")
    if not ref_path.exists():
        return [], None
    try:
        import torch
    except ImportError:
        return [], None
    ref = load_state(ref_path)
    groups = {"style_encoder": lambda k: k.startswith("style_encoder."),
              "HyperLoRA": lambda k: ".lora." in k}
    out = []
    for run in SWEEPS + [CONDITIONAL]:
        path = Path(f"checkpoints/t2sm/{run}/epoch_0150.ckpt")
        if not path.exists():
            continue
        state = load_state(path)
        dist = {}
        for name, select in groups.items():
            keys = [k for k in ref if select(k) and k in state]
            num = sum(float((state[k].float() - ref[k].float()).pow(2).sum()) for k in keys)
            den = sum(float(ref[k].float().pow(2).sum()) for k in keys)
            dist[name] = math.sqrt(num / den) if den > 0 else float("nan")
        out.append((run, dist))
    noise = [d["HyperLoRA"] for r, d in out if r in INFERENCE_ONLY]
    return out, (sum(noise) / len(noise) if noise else None)


def plot_epoch_eval(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    drawn = False
    for run in [BASELINE] + SWEEPS + [CONDITIONAL]:
        source = Path("outputs") / run / "epoch_eval" / "metrics.csv"
        if not source.exists():
            continue
        with source.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        epochs = [int(r["epoch"]) for r in rows]
        style = {"linewidth": 2.0 if run == BASELINE else 1.0,
                 "linestyle": "--" if run in INFERENCE_ONLY else "-"}
        for ax, key in zip(axes, ("SRA", "FID")):
            ax.plot(epochs, [float(r[key]) for r in rows], label=run, **style)
        drawn = True
    if not drawn:
        plt.close(fig)
        return None
    axes[0].set(xlabel="Epoch", ylabel="SRA top-1 (%)", ylim=(0, 100), title="Validation SRA")
    axes[1].set(xlabel="Epoch", ylabel="FID", title="Validation FID")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def summary():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    parts = ["# Experiment 2 — summary", ""]

    tests = test_rows()
    parts += ["## Test metrics (same as Table 1 of the paper)", "",
              md_table(["Run"] + [c[1] for c in TEST_COLUMNS],
                       [[label] + [fmt(values.get(col)) for col, _ in TEST_COLUMNS]
                        for label, values, _ in tests]), ""]
    gts = [float(v["gt_R_precision_top_3"]) for _, v, s in tests
           if s != "paper" and v.get("gt_R_precision_top_3")]
    if gts and max(gts) - min(gts) > 0.005:
        parts += [f"Note: the ground-truth R-precision varies across rows ({min(gts):.3f}–{max(gts):.3f}); "
                  "the test sampling was not identical in all evaluations.", ""]
    with (EVAL_DIR / "exp2_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "source"] + [c[0] for c in TEST_COLUMNS])
        for label, values, source in tests:
            writer.writerow([label, source] + [values.get(c[0], "") for c in TEST_COLUMNS])

    alpha = [(a, read_last_row(EVAL_DIR / f"exp2_conditional_ep0150_alpha{a}.csv")) for a in ALPHAS]
    alpha = [(a, r) for a, r in alpha if r is not None]
    if alpha:
        ref = read_last_row(EVAL_DIR / "exp2_baseline_ep0150_as_sg0.csv")
        rows = []
        if ref is not None:
            rows.append(["baseline @150, SG 0 (starting point)"] +
                        [fmt(ref.get(c)) for c, _ in TEST_COLUMNS[:6]])
        rows += [[f"α = {a}"] + [fmt(r.get(c)) for c, _ in TEST_COLUMNS[:6]] for a, r in alpha]
        parts += ["## α sweep (conditional loss, SG 0)", "",
                  md_table(["Row"] + [c[1] for c in TEST_COLUMNS[:6]], rows), ""]
        if len(alpha) >= 3:
            sra = [float(r["SRA_5"]) for _, r in alpha]
            rp = [float(r["R_precision_top_3"]) for _, r in alpha]
            up = all(b >= a for a, b in zip(sra, sra[1:]))
            down = all(b <= a for a, b in zip(rp, rp[1:]))
            parts += [f"SRA top-5 {'always increases' if up else 'does not always increase'} with α "
                      f"({sra[0]:.1f} → {sra[-1]:.1f}); R-prec top-3 "
                      f"{'always decreases' if down else 'does not always decrease'} ({rp[0]:.3f} → {rp[-1]:.3f}).", ""]

    ee = epoch_eval_rows()
    if ee:
        parts += ["## SRA/FID per epoch (validation, 256 samples)", "",
                  md_table(["Run", "Epoch", "SRA", "FID", "SRA mean of last 10", "FID mean of last 10"],
                           [[r, e, fmt(s, 1), fmt(f), fmt(ms, 1), fmt(mf)] for r, e, s, f, ms, mf in ee]), ""]
        plot = plot_epoch_eval(EVAL_DIR / "exp2_epoch_eval.png")
        if plot:
            parts += [f"Curves: `{plot}`", ""]

    vl = val_loss_rows()
    if vl:
        names = ["style", "supcon", "conditional_style", "conditional_content"]
        parts += ["## Validation losses (raw)", "", "`style` is the velocity MSE (L_vel).", "",
                  md_table(["Run", "Epoch"] + names,
                           [[r, e] + [fmt(v.get(n), 4) for n in names] for r, e, v in vl]), ""]

    wr, noise = weight_rows()
    if wr:
        parts += ["## Weight distance to baseline @150", "",
                  "Relative norm ‖θ_run − θ_base‖ / ‖θ_base‖. The inference-only runs (TW, SW, SG) "
                  "train exactly like the baseline; their mean measures the run-to-run noise.", "",
                  md_table(["Run", "style_encoder", "HyperLoRA", "HyperLoRA ÷ noise"],
                           [[r, f"{d['style_encoder']:.2%}", f"{d['HyperLoRA']:.2%}",
                             fmt(d["HyperLoRA"] / noise, 1) if noise else "—"] for r, d in wr]), ""]
        if noise == 0:
            parts += ["The inference-only runs came out bit-identical to the baseline (zero noise).", ""]

    text = "\n".join(parts) + "\n"
    (EVAL_DIR / "exp2_summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"[summary] {EVAL_DIR / 'exp2_summary.md'} and {EVAL_DIR / 'exp2_summary.csv'}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "check-configs":
        check_configs()
    elif command == "prune-latest" and len(sys.argv) == 4:
        prune_latest(sys.argv[2], sys.argv[3])
    elif command == "summary":
        summary()
    else:
        sys.exit(__doc__)
