# Routing (exec_match): fit on calibration (n=68), evaluated on test (n=130)

Baseline = best single model on calibration: **qwen3.8:27b**. `diff` = accuracy minus baseline on the same test questions, 95% paired-bootstrap CI. Latency = wall clock (vote: models in parallel); compute = GPU seconds spent (cascade/vote run several models).

| router | lam | accuracy | latency (s) | compute (s) | diff vs baseline [95% CI] | answers from |
|---|---|---|---|---|---|---|
| fixed:qwen3-coder:30b | 0.0 | 0.339 | 2.61 | 2.61 | +0.038 [+0.000, +0.077] | qwen3-coder:30b 130 |
| per-source | 0.01 | 0.339 | 2.61 | 2.61 | +0.038 [+0.000, +0.077] | qwen3-coder:30b 130 |
| source+lang | 0.01 | 0.339 | 2.61 | 2.61 | +0.038 [+0.000, +0.077] | qwen3-coder:30b 130 |
| per-source | 0.02 | 0.339 | 2.61 | 2.61 | +0.038 [+0.000, +0.077] | qwen3-coder:30b 130 |
| per-source | 0.05 | 0.339 | 2.61 | 2.61 | +0.038 [+0.000, +0.077] | qwen3-coder:30b 130 |
| logistic | 0.02 | 0.331 | 2.52 | 2.52 | +0.031 [-0.008, +0.077] | qwen3-coder:30b 99, glm-4.7-flash:latest 31 |
| logistic | 0.01 | 0.331 | 2.54 | 2.54 | +0.031 [-0.008, +0.077] | qwen3-coder:30b 107, glm-4.7-flash:latest 23 |
| vote:top3 |  | 0.331 | 52.71 | 57.57 | +0.031 [+0.000, +0.069] | qwen3.8:27b 117, qwen3-coder:30b 12, glm-4.7-flash:latest 1 |
| vote:top5 |  | 0.331 | 52.71 | 57.57 | +0.031 [+0.000, +0.069] | qwen3.8:27b 117, qwen3-coder:30b 12, glm-4.7-flash:latest 1 |
| vote:top3 |  | 0.331 | 52.71 | 57.57 | +0.031 [+0.000, +0.069] | qwen3.8:27b 117, qwen3-coder:30b 12, glm-4.7-flash:latest 1 |
| source+lang | 0.02 | 0.323 | 2.40 | 2.40 | +0.023 [-0.015, +0.061] | glm-4.7-flash:latest 68, qwen3-coder:30b 62 |
| source+lang | 0.05 | 0.323 | 2.40 | 2.40 | +0.023 [-0.015, +0.061] | glm-4.7-flash:latest 68, qwen3-coder:30b 62 |
| logistic | 0.05 | 0.323 | 2.50 | 2.50 | +0.023 [-0.015, +0.061] | qwen3-coder:30b 84, glm-4.7-flash:latest 46 |
| logistic | 0.0 | 0.315 | 39.52 | 39.52 | +0.015 [-0.015, +0.046] | qwen3.8:27b 99, qwen3-coder:30b 22, glm-4.7-flash:latest 9 |
| fixed:glm-4.7-flash:latest | 0.0 | 0.308 | 2.24 | 2.24 | +0.008 [-0.031, +0.046] | glm-4.7-flash:latest 130 |
| cascade:qwen3.8:27b>qwen3-coder:30b | 0.0 | 0.308 | 53.14 | 53.14 | +0.008 [+0.000, +0.023] | qwen3.8:27b 109, qwen3-coder:30b 21 |
| fixed:qwen3.8:27b | 0.0 | 0.300 | 52.71 | 52.71 | baseline | qwen3.8:27b 130 |
| per-source | 0.0 | 0.300 | 52.71 | 52.71 | +0.000 [+0.000, +0.000] | qwen3.8:27b 130 |
| source+lang | 0.0 | 0.300 | 52.71 | 52.71 | +0.000 [+0.000, +0.000] | qwen3.8:27b 130 |
| oracle |  | 0.346 | 2.58 | 2.58 | +0.046 [+0.015, +0.085] | glm-4.7-flash:latest 125, qwen3-coder:30b 4, qwen3.8:27b 1 |

## Agreement as confidence (vote:top3: qwen3.8:27b, qwen3-coder:30b, glm-4.7-flash:latest)

Models that returned the winning non-empty result (0 = all empty or failing). '>= agree' = answer only at this agreement or higher.

| agree | n | share | accuracy | coverage (>=) | accuracy (>=) |
|---|---|---|---|---|---|
| 3 | 73 | 56% | 0.452 | 56% | 0.452 |
| 2 | 27 | 21% | 0.333 | 77% | 0.420 |
| 1 | 13 | 10% | 0.077 | 87% | 0.381 |
| 0 | 17 | 13% | 0.000 | 100% | 0.331 |
