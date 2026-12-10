"""AB_results.xlsx + frontier figures from the A/B analysis outputs (scripts/ab_analysis.py).

    python scripts/ab_report.py "C:/Aulas/HTI Project/analysis_2026-12-10_AB"
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MAIN = ["run", "model", "mode", "sg", "lam", "tstar", "rootlock", "SRA_5", "hc_top5", "mclip_top5",
        "R_precision_top_3", "FID", "style_FID", "style_mean_dist", "root_err_m", "contact_agree",
        "emb_cos_neutral", "skate_ratio", "jerk"]
RENAME = {"SRA_5": "SRA top-5 (%)", "hc_top5": "hand-crafted style top-5 (%)", "mclip_top5": "MotionCLIP style top-5 (%)",
          "R_precision_top_3": "R-prec top-3", "style_FID": "style-FID", "root_err_m": "root xz error vs neutral (m)",
          "contact_agree": "foot-contact agreement vs neutral", "emb_cos_neutral": "evaluator cos vs neutral",
          "skate_ratio": "foot skating", "jerk": "jerk (m/s^3)"}
NOTES = [
    ("Protocol", "SMooDi test set (145 batches x 32, HumanML3D content x 100STYLE references), identical pairs and "
                 "initial noise (seed 1000 + batch) for every run; 50 DDIM steps; classifier in train mode as in the original protocol."),
    ("SRA top-5", "Style classifier of the original protocol (47 styles)."),
    ("hand-crafted / MotionCLIP style top-5", "Independent style readers: nearest centroid over the same 47 styles, "
                                              "centroids from 100STYLE clips outside the test list. Hand-crafted = z-scored "
                                              "local joint position mean/std, root height, joint speed and acceleration mean/std, "
                                              "root speeds. MotionCLIP = 263-dim checkpoint from MCM-LDM (mu)."),
    ("FID", "T2M evaluator FID vs the real HumanML3D content clips (original metric)."),
    ("style-FID", "T2M evaluator FID vs the real 100STYLE reference clips of the same test items."),
    ("style_mean_dist", "Mean over styles (>= 5 items) of the distance between generated and reference embedding means."),
    ("vs neutral", "Neutral = frozen SALAD (style branch off, no guidance) from the same noise and text."),
    ("sdedit t*", "Neutral clean latent re-noised to fraction t* of the schedule, then denoised with style (1.0 = normal)."),
    ("rootlock", "After every step the root latent part (root + hips + lower spine) is replaced by the neutral one."),
    ("real rows", "Real 100STYLE references / real HumanML3D content treated as the generated set; R-prec n/a."),
]


def main():
    root = Path(sys.argv[1])
    m = pd.read_csv(root / "AB_metrics.csv")
    per_style = pd.read_csv(root / "AB_per_style.csv") if (root / "AB_per_style.csv").exists() else None
    main_table = m[[c for c in MAIN if c in m.columns]]
    sheets = {"Main": main_table, "All metrics": m}
    if per_style is not None:
        sheets["Per style"] = per_style
    sheets["Notes"] = pd.DataFrame(NOTES, columns=["item", "definition"])
    with pd.ExcelWriter(root / "AB_results.xlsx", engine="openpyxl") as w:
        for name, frame in sheets.items():
            frame.rename(columns=RENAME).to_excel(w, sheet_name=name, index=False)
            sheet = w.sheets[name]
            for col in sheet.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                sheet.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 60)
                for c in col[1:]:
                    if isinstance(c.value, float):
                        c.number_format = "0.000"
            sheet.freeze_panes = "B2"
    gen = m[m["mode"].isin(["style", "neutral"])]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, x in zip(axes, ("SRA_5", "hc_top5", "mclip_top5")):
        for fam, marker in (("plain", "o"), ("sdedit", "s"), ("rootlock", "^")):
            sel = gen[gen.run.str.contains("rootlock")] if fam == "rootlock" else (
                gen[gen.run.str.contains("sdedit") & ~gen.run.str.contains("rootlock")] if fam == "sdedit"
                else gen[~gen.run.str.contains("sdedit|rootlock")])
            ax.scatter(sel[x], sel["R_precision_top_3"], marker=marker, label=fam)
            for _, r in sel.iterrows():
                ax.annotate(r.run, (r[x], r["R_precision_top_3"]), fontsize=6)
        t0 = gen[gen.run.str.match(r"^T0_sg\d+$")].sort_values(x)
        ax.plot(t0[x], t0["R_precision_top_3"], "k--", lw=1, label="T0 SG sweep")
        ax.set_xlabel(RENAME.get(x, x))
        ax.set_ylabel("R-prec top-3")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Style (three readers) vs content (R-prec top-3); dashed = T0 baseline SG 0/16/32/64")
    fig.tight_layout()
    fig.savefig(root / "frontier_style_vs_rprec.png", dpi=150)
    print(main_table.round(3).to_string(index=False))
    print(f"[saved] {root / 'AB_results.xlsx'}")


if __name__ == "__main__":
    main()
