# Request log

One line per request from João, with what was done. Newest last.

| Date | Request | Done |
|---|---|---|
| 2026-12-08 | Push the rewritten code as-is to a new branch | Branch `code-rewrite`, commit `bb25d15`: rewritten `src/style_salad`, `tests/`, `scripts/style_interp.py`, `pyproject.toml` (verified identical outputs, see the rewrite review) |
| 2026-12-08 | Fix the style-guidance bugs, no flags | Loss is now `1 - cos(normalize(StyleMLP(x0_hat)), s_ref)` per sample; the gradient is no longer normalized, so `style_guidance` is a real step size (it used to cancel out); per-step schedule restored as `model.style_guidance_schedule` (`start_frac`, `end_frac`, `schedule`) and `--style_guidance_start/_end/_schedule` in generate/evaluate; tests in `tests/test_style_guidance.py` |
| 2026-12-08 | Run the evaluation on the VM over SSH | Ran on deckyal-tsp (2x RTX 4090) in a separate copy `/home/hti_2025/hti_2026/style-salad-rewrite` (assets symlinked from `style-salad`); local PC lacks the full HumanML3D test motions |
| 2026-12-08 | Report new metrics; generate motions varying style guidance | Test metrics for strengths 0-64 vs the old code in `docs/results/style_guidance_fix/`; default `style_guidance` set to 32 in the configs; motion sweep (4 references x 7 strengths x 3 samples) via `scripts/style_guidance_sweep.py`, videos kept outside git |
| 2026-12-09 | Overnight tests T1-T7 (300 epochs each, eval every 150, SG 32 main, BVH examples, one results folder, spreadsheet; one GPU free by 9am) | T1 style switching per step (alternate A/B, switch at T%, velocity blend), T2 SupCon tau 0.25, T3 StyleMLP + temporal convs (~3x), T4 ~5x trainable (HyperLoRA rank 16/hidden 1024), T5 trainable style-only VAE encoder, T6 style cross-attention instead of HyperLoRA, T7 pose-statistics loss (mean/std; covariance unstable). Configs in `configs/overnight/`, scripts `overnight_infer.py`, `overnight_report.py`; results in `overnight_2026-12-09/` (VM and PC) |
