# Held-out vs. evaluation sample, by complexity

`complexity` (easy/medium/hard) is computed from the gold query by tools/normalize_datasets.py, so
the broker cannot see it. The evaluation sample was stratified by complexity (about one third hard);
the held-out questions follow the datasets' natural mix, where hard questions are rare. Accuracy of
the broker's answer (exec_match of the winning result) per KG, complexity and number of agreeing
models (of 3).

## Question mix

| | easy | medium | hard |
|---|---|---|---|
| wikidata: evaluation sample | 40% | 37% | 23% |
| wikidata: held-out | 38% | 62% | 0% |
| golem: evaluation sample | 34% | 34% | 32% |
| golem: held-out | 43% | 54% | 3% |
| qald10: whole dataset | 42% | 51% | 7% |
| qald9plus: whole dataset | 38% | 60% | 2% |
| golem: whole dataset | 61% | 36% | 3% |

## wikidata

| complexity | votes | evaluation sample | held-out |
|---|---|---|---|
| easy | 3 | 0.92 (n=25) | 0.90 (n=30) |
| easy | 2 | 0.61 (n=18) | 0.90 (n=10) |
| easy | 1 | 0.33 (n=18) | 0.43 (n=14) |
| easy | 0 | 0.00 (n=12) | 0.00 (n=20) |
| medium | 3 | 0.68 (n=19) | 0.75 (n=48) |
| medium | 2 | 0.38 (n=8) | 0.54 (n=24) |
| medium | 1 | 0.06 (n=16) | 0.34 (n=29) |
| medium | 0 | 0.00 (n=24) | 0.00 (n=19) |
| hard | 3 | 0.30 (n=10) | - |
| hard | 2 | 0.21 (n=14) | - |
| hard | 1 | 0.42 (n=12) | - |
| hard | 0 | 0.00 (n=7) | - |
| **3 votes, all** | | 0.72 (n=54) | 0.81 (n=78) |
| **3 votes, without hard** | | 0.82 (n=44) | 0.81 (n=78) |

## golem

| complexity | votes | evaluation sample | held-out |
|---|---|---|---|
| easy | 3 | 0.94 (n=33) | 0.94 (n=32) |
| easy | 2 | 0.62 (n=13) | 0.65 (n=17) |
| easy | 1 | 0.40 (n=10) | 0.20 (n=10) |
| easy | 0 | 0.00 (n=11) | 0.00 (n=5) |
| medium | 3 | 0.64 (n=39) | 0.54 (n=39) |
| medium | 2 | 0.33 (n=12) | 0.30 (n=23) |
| medium | 1 | 0.06 (n=16) | 0.25 (n=16) |
| medium | 0 | - | 0.00 (n=2) |
| hard | 3 | 0.00 (n=32) | 0.00 (n=2) |
| hard | 2 | 0.00 (n=14) | 0.00 (n=2) |
| hard | 1 | 0.00 (n=6) | - |
| hard | 0 | 0.00 (n=12) | 0.00 (n=1) |
| **3 votes, all** | | 0.54 (n=104) | 0.70 (n=73) |
| **3 votes, without hard** | | 0.78 (n=72) | 0.72 (n=71) |
