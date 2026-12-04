# Routing (exec_match): fit on calibration (n=270), evaluated on test (n=365)

Baseline = best single model on calibration: **qwen3.8:27b**. `diff` = accuracy minus baseline on the same test questions, 95% paired-bootstrap CI. Latency = wall clock (vote: models in parallel); compute = GPU seconds spent (cascade/vote run several models).

| router | lam | accuracy | latency (s) | compute (s) | diff vs baseline [95% CI] | answers from |
|---|---|---|---|---|---|---|
| vote:top7 |  | 0.326 | 7.24 | 24.02 | +0.041 [+0.016, +0.066] | qwen3.8:27b 293, glm-4.7-flash:latest 27, qwen3-coder:30b 21 |
| vote:top5 |  | 0.321 | 6.99 | 19.23 | +0.036 [+0.014, +0.060] | qwen3.8:27b 303, glm-4.7-flash:latest 27, qwen3-coder:30b 21 |
| vote:top3 |  | 0.315 | 6.48 | 12.70 | +0.030 [+0.011, +0.052] | qwen3.8:27b 321, glm-4.7-flash:latest 25, qwen3-coder:30b 19 |
| cascade:qwen3.8:27b>glm-4.7-flash:latest>qwen3-coder:30b | 0.0 | 0.307 | 8.77 | 8.77 | +0.022 [+0.005, +0.038] | qwen3.8:27b 209, qwen3-coder:30b 139, glm-4.7-flash:latest 17 |
| fixed:qwen3.8:27b | 0.0 | 0.285 | 5.81 | 5.81 | baseline | qwen3.8:27b 365 |
| fixed:qwen3-coder:30b | 0.0 | 0.282 | 3.40 | 3.40 | -0.003 [-0.033, +0.025] | qwen3-coder:30b 365 |
| source+lang | 0.0 | 0.282 | 4.65 | 4.65 | -0.003 [-0.019, +0.014] | qwen3.8:27b 175, glm-4.7-flash:latest 123, gemma4:12b 67 |
| source+lang | 0.01 | 0.280 | 4.17 | 4.17 | -0.005 [-0.027, +0.014] | qwen3.8:27b 148, glm-4.7-flash:latest 123, qwen2.5-coder:latest 67 |
| per-source | 0.01 | 0.277 | 4.30 | 4.30 | -0.008 [-0.027, +0.011] | glm-4.7-flash:latest 173, qwen3.8:27b 148, qwen3-coder:30b 44 |
| per-source | 0.0 | 0.277 | 4.72 | 4.72 | -0.008 [-0.025, +0.008] | qwen3.8:27b 192, glm-4.7-flash:latest 173 |
| source+lang | 0.02 | 0.271 | 3.11 | 3.11 | -0.014 [-0.047, +0.016] | qwen3-coder:30b 175, glm-4.7-flash:latest 123, qwen2.5-coder:latest 67 |
| cascade:glm-4.7-flash:latest>qwen3-coder:30b | 0.01 | 0.269 | 5.30 | 5.30 | -0.016 [-0.049, +0.016] | qwen3-coder:30b 197, glm-4.7-flash:latest 168 |
| source+lang | 0.05 | 0.266 | 2.87 | 2.87 | -0.019 [-0.052, +0.011] | qwen3-coder:30b 148, qwen2.5-coder:latest 111, glm-4.7-flash:latest 106 |
| per-source | 0.02 | 0.266 | 2.98 | 2.98 | -0.019 [-0.049, +0.011] | glm-4.7-flash:latest 173, qwen3-coder:30b 148, qwen2.5-coder:latest 44 |
| per-source | 0.05 | 0.266 | 2.98 | 2.98 | -0.019 [-0.049, +0.011] | glm-4.7-flash:latest 173, qwen3-coder:30b 148, qwen2.5-coder:latest 44 |
| logistic | 0.0 | 0.263 | 4.01 | 4.01 | -0.022 [-0.047, +0.005] | qwen3.8:27b 130, glm-4.7-flash:latest 92, qwen2.5-coder:latest 66 |
| logistic | 0.01 | 0.249 | 3.58 | 3.58 | -0.036 [-0.066, -0.005] | glm-4.7-flash:latest 95, qwen2.5-coder:latest 84, qwen3.8:27b 79 |
| logistic | 0.02 | 0.247 | 3.38 | 3.38 | -0.038 [-0.069, -0.008] | qwen2.5-coder:latest 104, glm-4.7-flash:latest 98, qwen3-coder:30b 70 |
| fixed:qwen2.5-coder:latest | 0.0 | 0.244 | 2.10 | 2.10 | -0.041 [-0.074, -0.008] | qwen2.5-coder:latest 365 |
| fixed:glm-4.7-flash:latest | 0.0 | 0.236 | 3.48 | 3.48 | -0.049 [-0.082, -0.016] | glm-4.7-flash:latest 365 |
| fixed:gemma4:12b | 0.0 | 0.230 | 4.44 | 4.44 | -0.055 [-0.085, -0.027] | gemma4:12b 365 |
| logistic | 0.05 | 0.225 | 2.91 | 2.91 | -0.060 [-0.096, -0.025] | qwen2.5-coder:latest 134, glm-4.7-flash:latest 116, qwen3-coder:30b 66 |
| fixed:llama3.1:8b | 0.0 | 0.203 | 2.63 | 2.63 | -0.082 [-0.120, -0.047] | llama3.1:8b 365 |
| fixed:llama3.2:3b | 0.0 | 0.101 | 2.16 | 2.16 | -0.184 [-0.227, -0.140] | llama3.2:3b 365 |
| oracle |  | 0.367 | 2.13 | 2.13 | +0.082 [+0.055, +0.112] | llama3.2:3b 168, qwen2.5-coder:latest 155, glm-4.7-flash:latest 12 |

## Agreement as confidence (vote:top3: qwen3.8:27b, glm-4.7-flash:latest, qwen3-coder:30b)

Models that returned the winning non-empty result (0 = all empty or failing). '>= agree' = answer only at this agreement or higher.

| agree | n | share | accuracy | coverage (>=) | accuracy (>=) |
|---|---|---|---|---|---|
| 3 | 100 | 27% | 0.680 | 27% | 0.680 |
| 2 | 79 | 22% | 0.392 | 49% | 0.553 |
| 1 | 66 | 18% | 0.242 | 67% | 0.469 |
| 0 | 120 | 33% | 0.000 | 100% | 0.315 |

## Agreement as confidence (vote:top7: qwen3.8:27b, glm-4.7-flash:latest, qwen3-coder:30b, gemma4:12b, qwen2.5-coder:latest, llama3.1:8b, llama3.2:3b)

Models that returned the winning non-empty result (0 = all empty or failing). '>= agree' = answer only at this agreement or higher.

| agree | n | share | accuracy | coverage (>=) | accuracy (>=) |
|---|---|---|---|---|---|
| 7 | 33 | 9% | 0.667 | 9% | 0.667 |
| 6 | 46 | 13% | 0.717 | 22% | 0.696 |
| 5 | 30 | 8% | 0.500 | 30% | 0.642 |
| 4 | 27 | 7% | 0.556 | 37% | 0.625 |
| 3 | 39 | 11% | 0.282 | 48% | 0.549 |
| 2 | 29 | 8% | 0.241 | 56% | 0.505 |
| 1 | 64 | 18% | 0.250 | 73% | 0.444 |
| 0 | 97 | 27% | 0.000 | 100% | 0.326 |
