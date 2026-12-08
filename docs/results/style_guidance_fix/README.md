# Style guidance fix: test metrics and motion sweep (2026-12-08)

Checkpoint `exp2_baseline/epoch_0300.ckpt` (sha256 62b6f910...), SMooDi test set (145 batches of 32),
TW 7.5, SW 1.5, 50 DDIM steps, seed 42. Run on the VM (deckyal-tsp, RTX 4090), branch `code-rewrite`.
"old" = the code before the fix (commit 4b1cb62), same VM and checkpoint.

| code | style_guidance | SRA top-1 | SRA top-5 | R-prec top-3 | FID | MM dist | FSR |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed | 0 | 37.3 | 63.0 | 0.758 | 0.87 | 3.36 | 0.080 |
| fixed | 4 | 49.2 | 73.5 | 0.746 | 1.01 | 3.44 | 0.081 |
| fixed | 8 | 54.4 | 77.2 | 0.732 | 1.11 | 3.49 | 0.082 |
| fixed | 16 | 59.8 | 80.6 | 0.719 | 1.25 | 3.56 | 0.083 |
| fixed | 32 | 64.7 | 83.8 | 0.709 | 1.46 | 3.65 | 0.086 |
| fixed | 64 | 69.5 | 86.9 | 0.689 | 1.86 | 3.80 | 0.092 |
| old | 0.75 (unit step) | 68.8 | 85.5 | 0.697 | 1.68 | 3.72 | 0.089 |

The configs now use `style_guidance: 32`. Files: `test_metrics_ep300.csv/.png` (metrics vs strength),
`motion_sweep_summary.csv/.png` (classifier probability of the reference style and style cosine for
the generated motions; MP4/BVH are not committed).
Note: the test-set style classifier still runs in training mode (dropout), so SRA has some noise.
