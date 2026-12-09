"""Build comparison.xlsx from the overnight results folder (one sub-folder per test).

    python scripts/overnight_report.py "C:/Aulas/HTI Project/overnight_2026-12-09"

Sheets: Main (SG 32), Test metrics (every SG, with differences from the baseline at the same SG),
Epoch eval (validation SRA/FID at epochs 150 and 300), Params, Examples (classifier
probabilities of the BVH examples), T1 switching.
"""
import sys
from pathlib import Path

import pandas as pd

METRICS = ["SRA", "SRA_3", "SRA_5", "R_precision_top_1", "R_precision_top_2", "R_precision_top_3", "FID",
           "Matching_score", "Diversity", "skate_ratio"]
RENAME = {"SRA": "SRA top-1 (%)", "SRA_3": "SRA top-3 (%)", "SRA_5": "SRA top-5 (%)",
          "R_precision_top_1": "R-prec top-1", "R_precision_top_2": "R-prec top-2",
          "R_precision_top_3": "R-prec top-3", "Matching_score": "MM dist", "skate_ratio": "Foot skating"}


def test_metrics(root):
    frames = []
    base = root / "T0_baseline_exp2_ep300" / "eval"
    sweep = pd.concat([pd.read_csv(p) for p in sorted(base.glob("sg_sweep_ep300_gpu*.csv"))])
    sweep["test"] = "T0 baseline exp2 ep300"
    frames.append(sweep)
    old = base / "old_code_ep300.csv"
    if old.exists():
        old = pd.read_csv(old)
        old["test"] = "T0 baseline, old guidance code"
        frames.append(old)
    for folder in sorted(root.glob("T[2-9]_*")):
        csv = folder / "eval" / "metrics.csv"
        if csv.exists():
            frame = pd.read_csv(csv)
            frame["test"] = folder.name.replace("_", " ", 1)
            frames.append(frame)
    table = pd.concat(frames, ignore_index=True)
    table = table[["test", "style_guidance"] + METRICS].sort_values(["test", "style_guidance"])
    baseline = table[table.test == "T0 baseline exp2 ep300"].set_index("style_guidance")
    for metric in ("SRA_5", "R_precision_top_3", "FID"):
        table[f"d_{metric}"] = [row[metric] - baseline[metric].get(row.style_guidance, float("nan"))
                                for _, row in table.iterrows()]
    return table


def main():
    root = Path(sys.argv[1])
    out = root / "comparison.xlsx"
    table = test_metrics(root)
    sheets = {"Main (SG 32)": table[table.style_guidance == 32], "Test metrics": table}

    epoch_rows = []
    for folder in sorted(root.glob("T[2-9]_*")):
        csv = folder / "training" / "epoch_eval" / "metrics.csv"
        if csv.exists():
            frame = pd.read_csv(csv)
            frame.insert(0, "test", folder.name)
            epoch_rows.append(frame)
    if epoch_rows:
        sheets["Epoch eval (val)"] = pd.concat(epoch_rows)
    params = root / "params.csv"
    if params.exists():
        sheets["Params"] = pd.read_csv(params)
    example_rows = []
    for folder in sorted(root.glob("T[2-9]_*")):
        csv = folder / "bvh" / "summary.csv"
        if csv.exists():
            frame = pd.read_csv(csv)
            frame.insert(0, "test", folder.name)
            example_rows.append(frame)
    if example_rows:
        examples = pd.concat(example_rows)
        sheets["Examples summary"] = (examples.assign(style=examples.file.str.extract(r"/(\w+?)_sample")[0])
                                      .groupby(["test", "set", "style"], dropna=False)[["p_Drunk", "p_Aeroplane"]]
                                      .mean().reset_index())
        sheets["Examples"] = examples
    t1 = root / "T1_style_switch" / "summary.csv"
    if t1.exists():
        frame = pd.read_csv(t1)
        sheets["T1 switching"] = frame.groupby(["run", "ddim_steps"], sort=False)[["p_Drunk", "p_Aeroplane"]] \
            .mean().reset_index()
        sheets["T1 samples"] = frame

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
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
