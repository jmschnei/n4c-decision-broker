# Routing (exec_match): fit on calibration (n=97), evaluated on test (n=86)

Baseline = best single model on calibration: **qwen3.8:27b**. `diff` = accuracy minus baseline on the same test questions, 95% paired-bootstrap CI. Latency = wall clock (vote: models in parallel); compute = GPU seconds spent (cascade/vote run several models).

| router | lam | accuracy | latency (s) | compute (s) | diff vs baseline [95% CI] | answers from |
|---|---|---|---|---|---|---|
| vote:top3 |  | 0.360 | 114.06 | 129.38 | +0.035 [-0.023, +0.093] | qwen3.8:27b 68, qwen3-coder:30b 13, glm-4.7-flash:latest 5 |
| vote:top5 |  | 0.360 | 114.06 | 129.38 | +0.035 [-0.023, +0.093] | qwen3.8:27b 68, qwen3-coder:30b 13, glm-4.7-flash:latest 5 |
| vote:top3 |  | 0.360 | 114.06 | 129.38 | +0.035 [-0.023, +0.093] | qwen3.8:27b 68, qwen3-coder:30b 13, glm-4.7-flash:latest 5 |
| cascade:glm-4.7-flash:latest>qwen3-coder:30b>qwen3.8:27b | 0.0 | 0.337 | 44.80 | 44.80 | +0.012 [-0.070, +0.081] | glm-4.7-flash:latest 50, qwen3.8:27b 26, qwen3-coder:30b 10 |
| source+lang | 0.0 | 0.337 | 93.80 | 93.80 | +0.012 [-0.023, +0.046] | qwen3.8:27b 67, glm-4.7-flash:latest 19 |
| source+lang | 0.05 | 0.326 | 7.53 | 7.53 | +0.000 [-0.093, +0.093] | glm-4.7-flash:latest 58, qwen3-coder:30b 28 |
| logistic | 0.05 | 0.326 | 7.55 | 7.55 | +0.000 [-0.081, +0.081] | glm-4.7-flash:latest 61, qwen3-coder:30b 25 |
| fixed:qwen3.8:27b | 0.0 | 0.326 | 113.99 | 113.99 | baseline | qwen3.8:27b 86 |
| per-source | 0.0 | 0.326 | 113.99 | 113.99 | +0.000 [+0.000, +0.000] | qwen3.8:27b 86 |
| logistic | 0.02 | 0.314 | 7.54 | 7.54 | -0.012 [-0.105, +0.070] | glm-4.7-flash:latest 57, qwen3-coder:30b 29 |
| logistic | 0.01 | 0.314 | 7.57 | 7.57 | -0.012 [-0.105, +0.070] | glm-4.7-flash:latest 52, qwen3-coder:30b 34 |
| per-source | 0.01 | 0.314 | 7.71 | 7.71 | -0.012 [-0.105, +0.081] | qwen3-coder:30b 44, glm-4.7-flash:latest 42 |
| source+lang | 0.01 | 0.314 | 7.71 | 7.71 | -0.012 [-0.105, +0.081] | qwen3-coder:30b 44, glm-4.7-flash:latest 42 |
| per-source | 0.02 | 0.314 | 7.71 | 7.71 | -0.012 [-0.105, +0.081] | qwen3-coder:30b 44, glm-4.7-flash:latest 42 |
| source+lang | 0.02 | 0.314 | 7.71 | 7.71 | -0.012 [-0.105, +0.081] | qwen3-coder:30b 44, glm-4.7-flash:latest 42 |
| per-source | 0.05 | 0.314 | 7.71 | 7.71 | -0.012 [-0.105, +0.081] | qwen3-coder:30b 44, glm-4.7-flash:latest 42 |
| fixed:glm-4.7-flash:latest | 0.0 | 0.314 | 7.85 | 7.85 | -0.012 [-0.093, +0.070] | glm-4.7-flash:latest 86 |
| logistic | 0.0 | 0.302 | 44.58 | 44.58 | -0.023 [-0.093, +0.046] | qwen3.8:27b 35, glm-4.7-flash:latest 29, qwen3-coder:30b 22 |
| fixed:qwen3-coder:30b | 0.0 | 0.267 | 7.54 | 7.54 | -0.058 [-0.151, +0.035] | qwen3-coder:30b 86 |
| oracle |  | 0.430 | 16.98 | 16.98 | +0.105 [+0.046, +0.174] | glm-4.7-flash:latest 76, qwen3.8:27b 6, qwen3-coder:30b 4 |

## Agreement as confidence (vote:top3: qwen3.8:27b, qwen3-coder:30b, glm-4.7-flash:latest)

Models that returned the winning non-empty result (0 = all empty or failing). '>= agree' = answer only at this agreement or higher.

| agree | n | share | accuracy | coverage (>=) | accuracy (>=) |
|---|---|---|---|---|---|
| 3 | 20 | 23% | 0.800 | 23% | 0.800 |
| 2 | 25 | 29% | 0.360 | 52% | 0.556 |
| 1 | 19 | 22% | 0.316 | 74% | 0.484 |
| 0 | 22 | 26% | 0.000 | 100% | 0.360 |
