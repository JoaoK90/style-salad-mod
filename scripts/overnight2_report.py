"""Build comparison.xlsx for the 2026-12-10 overnight (S1-S7) folder.

    python scripts/overnight2_report.py "C:/Aulas/HTI Project/overnight_2026-12-10"

Expected layout: S<k>_*/eval/metrics.csv (SG 0/16/32/64), S6_less_guidance/eval/prev_sg0_*.csv
(SG 0 of last night's models), _reference_2026-12-09/{T0_baseline_exp2_ep300/sg_sweep_*.csv, T2..T7_*/metrics.csv}.

Sheets: Main (SG 32) with the S6 best-SG columns, S6 best SG, Test metrics (every SG, with
differences from the baseline at the same SG), Epoch eval (val), Params, Examples summary, Examples.

S6 rule: target = baseline SRA top-5 at SG 32. Per test, among the evaluated SGs that reach the
target, the one with the best R-prec top-3 (then lowest FID); also the SG where SRA top-5 crosses
the target by linear interpolation between evaluated SGs, with R-prec/FID interpolated there.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["SRA", "SRA_3", "SRA_5", "R_precision_top_1", "R_precision_top_2", "R_precision_top_3", "FID",
           "Matching_score", "Diversity", "skate_ratio"]
RENAME = {"SRA": "SRA top-1 (%)", "SRA_3": "SRA top-3 (%)", "SRA_5": "SRA top-5 (%)",
          "R_precision_top_1": "R-prec top-1", "R_precision_top_2": "R-prec top-2",
          "R_precision_top_3": "R-prec top-3", "Matching_score": "MM dist", "skate_ratio": "Foot skating"}
BASE = "T0 baseline exp2 ep300"
REF = "_reference_2026-12-09"
PREV = {"t2_supcon_t025": "T2 supcon tau025 (12-09)", "t3_stylemlp_temporal": "T3 stylemlp temporal (12-09)",
        "t4_params5x": "T4 params 5x (12-09)", "t5_style_vae": "T5 style vae encoder (12-09)",
        "t6_style_attention": "T6 style cross attention (12-09)", "t7_style_stats": "T7 style stats loss (12-09)"}


def new_tests(root):
    return sorted(p for p in root.glob("S[0-9]_*") if p.is_dir() and p.name != "S6_less_guidance")


def test_metrics(root):
    frames = []
    ref = root / REF
    sweep = pd.concat([pd.read_csv(p) for p in sorted((ref / "T0_baseline_exp2_ep300").glob("sg_sweep_ep300_gpu*.csv"))])
    sweep["test"] = BASE
    frames.append(sweep)
    prev = {}
    for folder in sorted(ref.glob("T[2-7]_*")):
        frame = pd.read_csv(folder / "metrics.csv")
        frame["test"] = folder.name.replace("_", " ") + " (12-09)"
        prev[frame["run"].iloc[0].split("/")[-1]] = frame
    for csv in sorted((root / "S6_less_guidance" / "eval").glob("prev_sg0_*.csv")):
        name = csv.stem.replace("prev_sg0_", "")
        frame = pd.read_csv(csv)
        if name in prev:
            frame["test"] = prev[name]["test"].iloc[0]
            prev[name] = pd.concat([prev[name], frame])
        else:
            frame["test"] = PREV.get(name, name) + " SG0 only"
            prev[name] = frame
    frames += list(prev.values())
    for folder in new_tests(root):
        csv = folder / "eval" / "metrics.csv"
        if csv.exists():
            frame = pd.read_csv(csv)
            frame["test"] = folder.name.replace("_", " ", 1)
            frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table = table[["test", "style_guidance"] + METRICS].sort_values(["test", "style_guidance"])
    table = table.drop_duplicates(["test", "style_guidance"], keep="last")
    baseline = table[table.test == BASE].set_index("style_guidance")
    for metric in ("SRA_5", "R_precision_top_3", "FID"):
        table[f"d_{metric}"] = [row[metric] - baseline[metric].get(row.style_guidance, float("nan"))
                                for _, row in table.iterrows()]
    return table, float(baseline.loc[32.0, "SRA_5"])


def best_sg(table, target):
    rows = []
    for test, group in table.groupby("test", sort=False):
        g = group.sort_values("style_guidance")
        ok = g[g.SRA_5 >= target]
        row = {"test": test, "target SRA top-5": target, "SGs evaluated": "/".join(f"{s:g}" for s in g.style_guidance)}
        if len(ok):
            best = ok.sort_values(["R_precision_top_3", "FID"], ascending=[False, True]).iloc[0]
            row.update({"best SG (evaluated)": best.style_guidance, "SRA top-5 @best": best.SRA_5,
                        "R-prec top-3 @best": best.R_precision_top_3, "FID @best": best.FID})
        else:
            top = g.sort_values("SRA_5").iloc[-1]
            row.update({"best SG (evaluated)": f"not reached (max {top.SRA_5:.1f} @SG{top.style_guidance:g})"})
        sg, sra = g.style_guidance.to_numpy(float), g.SRA_5.to_numpy(float)
        cross = None
        for i in range(len(sg) - 1):
            if (sra[i] - target) * (sra[i + 1] - target) <= 0 and sra[i] != sra[i + 1]:
                cross = sg[i] + (target - sra[i]) * (sg[i + 1] - sg[i]) / (sra[i + 1] - sra[i])
                break
        if sra[0] >= target:
            cross = sg[0]
        if cross is not None:
            row.update({"SG matching target (interp)": round(cross, 1),
                        "R-prec top-3 (interp)": np.interp(cross, sg, g.R_precision_top_3),
                        "FID (interp)": np.interp(cross, sg, g.FID)})
        rows.append(row)
    return pd.DataFrame(rows)


def gather(root, rel, tests):
    rows = []
    for folder in tests:
        csv = folder / rel
        if csv.exists():
            frame = pd.read_csv(csv)
            frame.insert(0, "test", folder.name)
            rows.append(frame)
    return pd.concat(rows) if rows else None


def main():
    root = Path(sys.argv[1])
    out = root / "comparison.xlsx"
    table, target = test_metrics(root)
    best = best_sg(table, target)
    shown = ~table.test.str.match(r"T[2347] ")  # last night: only T5 and T6 in the main sheet
    main_sheet = table[(table.style_guidance == 32) & shown].merge(
        best[["test", "best SG (evaluated)", "SG matching target (interp)", "R-prec top-3 (interp)", "FID (interp)"]],
        on="test", how="left")
    sheets = {"Main (SG 32)": main_sheet, "S6 best SG": best, "Test metrics": table}
    tests = new_tests(root)
    epoch = gather(root, "training/epoch_eval/metrics.csv", tests)
    if epoch is not None:
        sheets["Epoch eval (val)"] = epoch
    if (root / "params.csv").exists():
        sheets["Params"] = pd.read_csv(root / "params.csv")
    examples = gather(root, "bvh/summary.csv", tests)
    if examples is not None:
        sheets["Examples summary"] = (examples.assign(style=examples.file.str.extract(r"/(\w+?)_sample")[0])
                                      .groupby(["test", "set", "style"], dropna=False)[["p_Drunk", "p_Aeroplane"]]
                                      .mean().reset_index())
        sheets["Examples"] = examples

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.rename(columns=RENAME).to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            for column in sheet.columns:
                width = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column)
                sheet.column_dimensions[column[0].column_letter].width = min(max(10, width + 2), 45)
                for cell in column[1:]:
                    if isinstance(cell.value, float):
                        cell.number_format = "0.000"
            sheet.freeze_panes = "B2"
    print(main_sheet[["test", "SRA_5", "R_precision_top_3", "FID", "best SG (evaluated)",
                      "SG matching target (interp)"]].to_string(index=False))
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
