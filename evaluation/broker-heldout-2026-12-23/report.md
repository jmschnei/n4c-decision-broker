# SPARQL broker on held-out questions

343 questions scored. Excluded: {'exec_unavailable': 1, 'exec_gold_empty': 6} (gold query failed or empty, endpoint unavailable). `accuracy` = exec_match of the returned answer (no answer counts as wrong), 95% Wilson CI; `calibration` = what the evaluation sample predicted for the same agreement levels.

## golem (n=149; decided >= 4 votes, review >= 2)

| status | n | share | accuracy [95% CI] | calibration |
|---|---|---|---|---|
| decided | 0 | 0.000 | - | - |
| review | 115 | 0.772 | 0.600 [0.51, 0.69] | 0.475 |
| escalated | 34 | 0.228 | 0.176 [0.08, 0.34] | 0.091 |

| votes | n | share | accuracy [95% CI] | calibration |
|---|---|---|---|---|
| 3 | 73 | 0.490 | 0.699 [0.59, 0.79] | 0.538 |
| 2 | 42 | 0.282 | 0.429 [0.29, 0.58] | 0.308 |
| 1 | 26 | 0.174 | 0.231 [0.11, 0.42] | 0.156 |
| 0 | 8 | 0.054 | 0.000 [0.00, 0.32] | 0.000 |

| | exec_match | latency p50 / p90 (s) |
|---|---|---|
| glm-4.7-flash:latest | 0.423 | 103.3 / 205.8 |
| qwen3-coder:30b | 0.483 | 109.5 / 207.3 |
| qwen3.8:27b | 0.497 | 98.5 / 199.5 |
| **vote** (broker answer) | 0.503 | 155.3 / 225.3 |
| oracle (any model right) | 0.577 | |

## wikidata (n=194; decided >= 3 votes, review >= 2)

| status | n | share | accuracy [95% CI] | calibration |
|---|---|---|---|---|
| decided | 78 | 0.402 | 0.808 [0.71, 0.88] | 0.722 |
| review | 34 | 0.175 | 0.647 [0.48, 0.79] | 0.425 |
| escalated | 82 | 0.423 | 0.195 [0.12, 0.29] | 0.135 |

| votes | n | share | accuracy [95% CI] | calibration |
|---|---|---|---|---|
| 3 | 78 | 0.402 | 0.808 [0.71, 0.88] | 0.722 |
| 2 | 34 | 0.175 | 0.647 [0.48, 0.79] | 0.425 |
| 1 | 43 | 0.222 | 0.372 [0.24, 0.52] | 0.261 |
| 0 | 39 | 0.201 | 0.000 [0.00, 0.09] | 0.000 |

| | exec_match | latency p50 / p90 (s) |
|---|---|---|
| glm-4.7-flash:latest | 0.433 | 96.8 / 225.5 |
| qwen3-coder:30b | 0.428 | 137.1 / 214.5 |
| qwen3.8:27b | 0.500 | 145.2 / 210.4 |
| **vote** (broker answer) | 0.521 | 165.0 / 270.7 |
| oracle (any model right) | 0.541 | |

| source | n | vote accuracy | decided |
|---|---|---|---|
| qald10 | 97 | 0.443 | 34 |
| qald9plus | 97 | 0.598 | 44 |
