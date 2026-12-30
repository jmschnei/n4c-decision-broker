# SPARQL broker on held-out questions

340 questions scored. Excluded: {'exec_unavailable': 3, 'exec_gold_empty': 6, 'exec_gold_failed': 1} (gold query failed or empty, endpoint unavailable). `accuracy` = exec_match of the returned answer (no answer counts as wrong), 95% Wilson CI; `calibration` = what the evaluation sample predicted for the same agreement levels.

## golem (n=148; decided >= 4 votes, review >= 2)

| status | n | share | accuracy [95% CI] | calibration |
|---|---|---|---|---|
| decided | 0 | 0.000 | - | - |
| review | 113 | 0.764 | 0.593 [0.50, 0.68] | 0.475 |
| escalated | 35 | 0.236 | 0.171 [0.08, 0.33] | 0.091 |

| votes | n | share | accuracy [95% CI] | calibration |
|---|---|---|---|---|
| 3 | 72 | 0.486 | 0.708 [0.59, 0.80] | 0.538 |
| 2 | 41 | 0.277 | 0.390 [0.26, 0.54] | 0.308 |
| 1 | 24 | 0.162 | 0.250 [0.12, 0.45] | 0.156 |
| 0 | 11 | 0.074 | 0.000 [0.00, 0.26] | 0.000 |

| | exec_match | latency p50 / p90 (s) |
|---|---|---|
| glm-4.7-flash:latest | 0.439 | 5.8 / 13.3 |
| qwen3-coder:30b | 0.466 | 5.7 / 18.5 |
| qwen3.8:27b | 0.486 | 9.6 / 18.2 |
| **vote** (broker answer) | 0.493 | 10.3 / 23.3 |
| oracle (any model right) | 0.568 | |

| complexity | votes | n | accuracy |
|---|---|---|---|
| easy | 3 | 33 | 0.939 |
| easy | 2 | 15 | 0.600 |
| easy | 1 | 11 | 0.182 |
| easy | 0 | 5 | 0.000 |
| medium | 3 | 36 | 0.556 |
| medium | 2 | 25 | 0.280 |
| medium | 1 | 13 | 0.308 |
| medium | 0 | 5 | 0.000 |
| hard | 3 | 3 | 0.000 |
| hard | 2 | 1 | 0.000 |
| hard | 0 | 1 | 0.000 |

## wikidata (n=192; decided >= 3 votes, review >= 2)

| status | n | share | accuracy [95% CI] | calibration |
|---|---|---|---|---|
| decided | 78 | 0.406 | 0.795 [0.69, 0.87] | 0.722 |
| review | 34 | 0.177 | 0.647 [0.48, 0.79] | 0.425 |
| escalated | 80 | 0.417 | 0.188 [0.12, 0.29] | 0.135 |

| votes | n | share | accuracy [95% CI] | calibration |
|---|---|---|---|---|
| 3 | 78 | 0.406 | 0.795 [0.69, 0.87] | 0.722 |
| 2 | 34 | 0.177 | 0.647 [0.48, 0.79] | 0.425 |
| 1 | 38 | 0.198 | 0.395 [0.26, 0.55] | 0.261 |
| 0 | 42 | 0.219 | 0.000 [0.00, 0.08] | 0.000 |

| | exec_match | latency p50 / p90 (s) |
|---|---|---|
| glm-4.7-flash:latest | 0.422 | 7.0 / 12.0 |
| qwen3-coder:30b | 0.411 | 7.8 / 11.7 |
| qwen3.8:27b | 0.500 | 12.9 / 18.6 |
| **vote** (broker answer) | 0.516 | 29.1 / 47.1 |
| oracle (any model right) | 0.547 | |

| complexity | votes | n | accuracy |
|---|---|---|---|
| easy | 3 | 29 | 0.931 |
| easy | 2 | 10 | 0.800 |
| easy | 1 | 13 | 0.462 |
| easy | 0 | 22 | 0.000 |
| medium | 3 | 49 | 0.714 |
| medium | 2 | 24 | 0.583 |
| medium | 1 | 25 | 0.360 |
| medium | 0 | 20 | 0.000 |

| source | n | vote accuracy | decided |
|---|---|---|---|
| qald10 | 96 | 0.438 | 31 |
| qald9plus | 96 | 0.594 | 47 |
