
### Per model

| group | n | syntax_valid | exact_match | skeleton_match | iri_f1 | exec_match | exec_n | exec_excluded | repaired | latency_p50_s | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| glm-4.7-flash:latest | 200 | 0.905 | 0.085 | 0.11 | 0.6714 | 0.3216 | 199 | 1 | 0 | 2.2 | 27.343 |
| qwen3-coder:30b | 200 | 0.89 | 0.13 | 0.145 | 0.6807 | 0.3618 | 199 | 1 | 0 | 2.587 | 21.6664 |
| qwen3.8:27b | 200 | 0.905 | 0.115 | 0.14 | 0.676 | 0.345 | 200 | 0 | 0 | 52.143 | 1.5074 |

### Per model x source

| group | n | syntax_valid | exact_match | skeleton_match | iri_f1 | exec_match | exec_n | exec_excluded | repaired | latency_p50_s | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| glm-4.7-flash:latest|golem | 200 | 0.905 | 0.085 | 0.11 | 0.6714 | 0.3216 | 199 | 1 | 0 | 2.2 | 27.343 |
| qwen3-coder:30b|golem | 200 | 0.89 | 0.13 | 0.145 | 0.6807 | 0.3618 | 199 | 1 | 0 | 2.587 | 21.6664 |
| qwen3.8:27b|golem | 200 | 0.905 | 0.115 | 0.14 | 0.676 | 0.345 | 200 | 0 | 0 | 52.143 | 1.5074 |

### Per model x complexity

| group | n | syntax_valid | exact_match | skeleton_match | iri_f1 | exec_match | exec_n | exec_excluded | repaired | latency_p50_s | tokens_per_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| glm-4.7-flash:latest|easy | 68 | 0.9559 | 0.2206 | 0.2941 | 0.8485 | 0.5373 | 67 | 1 | 0 | 2.201 | 27.7813 |
| glm-4.7-flash:latest|hard | 64 | 1.0 | 0.0 | 0.0 | 0.4024 | 0.0 | 64 | 0 | 0 | 2.07 | 27.3381 |
| glm-4.7-flash:latest|medium | 68 | 0.7647 | 0.0294 | 0.0294 | 0.7476 | 0.4118 | 68 | 0 | 0 | 2.36 | 26.9091 |
| qwen3-coder:30b|easy | 68 | 1.0 | 0.3382 | 0.3824 | 0.8958 | 0.6176 | 68 | 0 | 0 | 2.676 | 21.8044 |
| qwen3-coder:30b|hard | 64 | 1.0 | 0.0 | 0.0 | 0.406 | 0.0 | 64 | 0 | 0 | 2.492 | 21.815 |
| qwen3-coder:30b|medium | 68 | 0.6765 | 0.0441 | 0.0441 | 0.7243 | 0.4478 | 67 | 1 | 0 | 2.622 | 21.3884 |
| qwen3.8:27b|easy | 68 | 0.9853 | 0.2794 | 0.3529 | 0.8836 | 0.5882 | 68 | 0 | 0 | 52.224 | 1.56 |
| qwen3.8:27b|hard | 64 | 1.0 | 0.0 | 0.0 | 0.417 | 0.0 | 64 | 0 | 0 | 50.683 | 1.4809 |
| qwen3.8:27b|medium | 68 | 0.7353 | 0.0588 | 0.0588 | 0.7123 | 0.4265 | 68 | 0 | 0 | 54.315 | 1.4796 |
