# n4c-decision-broker

**Confidence-governed model broker** for *System One* decision models served **locally by
[Ollama](https://docs.ollama.com/capabilities/decision)** (default: `nimble`, 9B). The model
evaluates typed questions (Choice / Score / Noul) against a *state* and returns **typed
answers with probability distributions and a confidence value**. The API
(`POST /v1/systemone`) is Jev-compatible, so hosted Jev or Ollama cloud models also work by
changing the base URL.

`n4c-decision-broker` wraps the model in a governance layer for production use inside NFDI4Culture
pipelines:

```
        ┌────────────┐  state + questions  ┌────────────┐
 app ──▶│  broker    │ ───────────────────▶ │   Ollama  │
        │ (this pkg) │ ◀─────────────────── │ ollama local│
        └─────┬──────┘   answers+confidence └────────────┘
              │ confidence routing per question
   ┌──────────┼──────────────────────────────┐
   ▼          ▼                              ▼
 decided    review (flagged)            escalated
  auto       human-confirm queue      fallback LLM or human hold
   │          │                              │
   └──────────┴──────────────┬───────────────┘
                             ▼
                  cache · audit log · metrics
```

## Why a broker, not a direct API call?

| Concern | How the broker handles it |
|---|---|
| **Calibrated uncertainty** | Every answer is routed by confidence: `decided` (act), `review` (flag for confirmation), `escalated` (model is unsure) |
| **Fallback** | Escalated questions can be re-asked to an OpenAI-compatible LLM (non-calibrated, clearly marked) or held for a human |
| **Noul semantics** | Noul values are probabilities: ≥ 0.7 → yes, ≤ 0.3 → no, in between → review band (per TypeSafe docs) |
| **Cost** | One Ollama call evaluates *all* questions for a state in parallel; identical states are served from cache |
| **Traceability (NFDI)** | JSONL audit log of every decision: status, probabilities, confidence, thresholds, route, latency |
| **Batch enrichment** | `broker.batch()` for enriching whole collections (e.g. museum catalog records) |

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[server,dev]"
ollama pull nimble            # needs Ollama >= 0.35; no API key required
# optional: OLLAMA_HOST / N4C_BROKER_BASE_URL, N4C_BROKER_MODEL (see .env.example)
```

## Python API

```python
from n4c_decision_broker import ModelBroker, QuestionSpec, QuestionPolicy, JevClient

broker = ModelBroker(
    client=JevClient(model="nimble"),   # local Ollama (alias: OllamaClient)
    policy=QuestionPolicy(auto_threshold=0.85, review_threshold=0.5),
)

resp = broker.decide(
    state="Record #42: 'Kupferstich, Ansicht von Rom, 17. Jh.'",
    questions=[
        QuestionSpec(id="period", type="choice",
                     instructions="Historical period of the object",
                     criteria={"early_modern": "1500-1800",
                               "modern": "1800-1945",
                               "contemporary": "1945-present"}),
        QuestionSpec(id="open_access", type="noul",
                     instructions="The record contains no personal data and no rights issues"),
    ],
)

for a in resp.answers:
    print(a.question_id, a.status, a.choice or a.noul_label, a.confidence, a.source)
```

Batch over a collection:

```python
records = ["Kupferstich, Ansicht von Rom, 17. Jh.", "Photographie, Bauhaus, 1927"]
results = broker.batch(records, questions=questions)
```

## CLI

```bash
# Single decision (local Nimble call)
n4c-decision-broker decide \
  --state "Kupferstich, Ansicht von Rom, 17. Jh." \
  --choice period=Historical period of the object|early_modern:1400-1800|modern:1800-1945|contemporary:1945-present \
  --noul open_access=The record contains no personal data and no rights issues

# Questions from JSON instead of flags
n4c-decision-broker decide --state "..." --questions-file examples/questions.example.json

# Offline demo (no API key needed) — shows decided / review / escalated paths
n4c-decision-broker demo

# Batch enrich records from JSON, write results to JSONL
n4c-decision-broker batch --input examples/records.example.json \
                 --questions-file examples/questions.example.json --out audit/batch.jsonl

# Introspection
n4c-decision-broker metrics
n4c-decision-broker audit --limit 10
```

## REST server

```bash
n4c-decision-broker serve --host 127.0.0.1 --port 8787
```

**Authentication.** Set `N4C_BROKER_API_KEYS` (comma-separated, several keys allow rotation)
and send `Authorization: Bearer <key>` or `X-API-Key: <key>`. Everything except
`/v1/broker/health` requires a key. `serve` refuses to bind to a non-loopback host
without keys; on `127.0.0.1` it runs open with a warning.

```bash
export N4C_BROKER_API_KEYS=$(python3 -c "import secrets;print(secrets.token_urlsafe(32))")
n4c-decision-broker serve --host 0.0.0.0
```

| Endpoint | Description |
|---|---|
| `POST /v1/broker/decide` | Single decision (body: `state`, `questions`, optional `policy`) |
| `POST /v1/broker/batch` | Batch decisions (body: `records`, `questions`) |
| `POST /v1/broker/sparql` | Text-to-SPARQL by model agreement (body: `question`, `kg`, `language`; needs `--sparql-policy` or `--sparql-models`) |
| `GET  /v1/broker/health` | Liveness |
| `GET  /v1/broker/metrics` | Calls, errors, cache stats, policy |
| `GET  /v1/broker/audit?limit=20` | Recent audit entries |

## Text-to-SPARQL with agreement routing

`SparqlEnsemble` sends a question to several Ollama models in parallel and runs each model's
query on the knowledge graph. It then groups identical results; row and column order are
ignored. The largest group wins, and its size (the number of agreeing models) decides the
status:

| votes for the winning non-empty result | status |
|---|---|
| ≥ `decided_min_votes` | `decided` |
| ≥ `review_min_votes` | `review` |
| fewer, or every query empty or failing | `escalated` |

The thresholds are set per knowledge graph and calibrated on scored evaluation runs
(`calibrate-sparql`). The shipped file `evaluation/sparql_agreement_policy.json` comes from
qwen3.8:27b, glm-4.7-flash and qwen3-coder:30b:

| KG | 3/3 agree | 2/3 | 1/3 | none | policy |
|---|---|---|---|---|---|
| wikidata (QALD, with entity linking) | 30% of questions, 0.72 correct | 22%, 0.43 | 25%, 0.26 | 24%, 0.00 | decided ≥ 3, review ≥ 2 |
| golem (with schema) | 53%, 0.54 | 20%, 0.31 | 16%, 0.16 | 12%, 0.00 | never decided, review ≥ 2 |

On GOLEM all three models often miss the benchmark's fixed answer format in the same way, so
even full agreement only reaches review. The thresholds hold only for the models they were
calibrated on: the ensemble warns if the configured models differ.

The models get the same prompts as in the evaluation: few-shot examples by word overlap,
Wikidata label-search candidates and the GOLEM schema. Prompting lives in
`n4c_decision_broker/text2sparql.py`, which `tools/eval` also loads.

```python
from n4c_decision_broker import SparqlEnsemble, WikidataLinker
from n4c_decision_broker.sparql import load_examples, load_policy_file

ens = SparqlEnsemble(
    models=["qwen3.8:27b", "glm-4.7-flash:latest", "qwen3-coder:30b"],
    policies=load_policy_file("evaluation/sparql_agreement_policy.json"),
    examples=load_examples(["datasets/normalized/qald10.jsonl", "datasets/normalized/golem.jsonl"]),
    linker=WikidataLinker(user_agent="my-app/0.1 (mailto:you@institution)"),  # Wikidata needs contact info
)
d = ens.answer("Wer hat Solaris gedreht?", kg="wikidata", language="de")
d.status, d.votes, d.sparql, d.result      # plus d.candidates: every model's query, hash, rows, error
```

```bash
n4c-decision-broker sparql --kg golem --question "How many chapters does Two Hearts Divided have?" \
    --sparql-policy evaluation/sparql_agreement_policy.json --examples datasets/normalized/golem.jsonl
n4c-decision-broker link-cache --examples datasets/normalized/qald10.jsonl \
    --examples datasets/normalized/qald9plus.jsonl --link-cache audit/wikidata_search_cache.jsonl
n4c-decision-broker calibrate-sparql --models "qwen3.8:27b glm-4.7-flash:latest qwen3-coder:30b" \
    --scores evaluation/eval-linked-2026-12-08/item_scores.jsonl \
    --scores evaluation/eval-schema-2026-12-08/item_scores.jsonl --out evaluation/sparql_agreement_policy.json
```

Every answer is written to the audit log (`"type": "sparql"`), including all candidate queries.

### Validating the broker on held-out questions

The thresholds were calibrated on the evaluation sample, so their accuracy must be checked on
questions outside it. One Slurm job runs the whole pipeline:

1. `tools/eval/heldout.py` picks questions that are not in `eval_sample.jsonl`. The default is
   150 GOLEM, 100 QALD-10 and 100 QALD-9-plus. For QALD it also skips every language version
   of a sampled question. All GOLEM templates appear in the sample, so the GOLEM questions are
   new instances of known templates.
2. `n4c-decision-broker sparql-batch` answers the questions through `SparqlEnsemble`, with all
   three models loaded in one Ollama server. Each question's own dataset row is passed to
   `answer(item=...)`, so few-shot retrieval excludes it as in the evaluation. The run is
   resumable.
3. `tools/eval/score_broker.py` scores every answer with score.py's `exec_match`. It writes
   `report.md` with the accuracy per status and per agreement level, next to the accuracy the
   calibration predicted, plus each model alone, the vote, the oracle and the latency. Its
   `item_scores.jsonl` uses score.py's format, so `calibrate-sparql`, `route.py` and
   `compare.py` also accept it.

```bash
export N4C_EVAL_USER_AGENT='n4c-broker/0.1 (mailto:you@institution)'
bash slurm/submit_broker.sh --partition P --limit 3       # smoke test: 3 questions per source
bash slurm/submit_broker.sh --partition P                 # full run (resumes the smoke test)
bash slurm/submit_broker.sh --partition P --cpu-partition C --warm-links --run-name broker-warm
#   first a CPU job (~1 h) caches the Wikidata links of all few-shot examples except the
#   questions to answer (their own searches stay uncached, as for new questions in production)
# -> $N4C_WORK/results/broker/scores/report.md
```

The node needs internet (the GOLEM and Wikidata endpoints, and Wikidata search) and enough GPU
memory for the three models at once, about 60 GB: one 80 GB GPU or `--gres gpu:2`. After the
warm-up the job checks `api/ps` and warns if a model is not fully on the GPU;
`N4C_BROKER_REQUIRE_FIT=1` makes it abort instead. The job installs pydantic into
`$N4C_WORK/pylib_broker` if the image lacks it.

**Results (2026-12-23, 343 held-out questions; `evaluation/broker-heldout-2026-12-23/`).** The
calibrated policy holds:

| KG | decided | review | escalated | vote / best single model / oracle |
|---|---|---|---|---|
| wikidata | 40% of questions, **0.81** correct [0.71, 0.88] (calibration: 0.72) | 18%, 0.65 (0.43) | 42%, 0.20 (0.14) | 0.52 / 0.50 / 0.54 |
| golem | never (policy) | 77%, 0.60 (0.48) | 23%, 0.18 (0.09) | 0.50 / 0.50 / 0.58 |

- **Accuracy rises with agreement, as in the calibration.** When no model returns a useful
  result (0 votes), the answer is never correct.
- **All accuracies are higher than calibrated because the question mix differs, not because the
  models got better.** The evaluation sample was stratified by complexity, so about a third of
  its questions were hard. The held-out questions follow the datasets' natural mix, with 0–3%
  hard. Within the same complexity, accuracy matches the evaluation: Wikidata easy 3/3 is 0.92
  vs 0.90, and 3/3 without hard questions is 0.82 vs 0.81
  (`evaluation/broker-heldout-2026-12-23/complexity.md`). So 0.72 is the pessimistic figure for
  `decided` on Wikidata, and about 0.8 is what to expect on typical questions.
- **GOLEM stays "never decided".** 3/3 reaches 0.70 on held-out questions, but almost all of
  that comes from easy ones (0.94); on medium ones it is 0.54, and pooled with the evaluation
  it is 0.60.
- **Voting barely raises accuracy (+0.02 over the best single model).** Its value is the
  gold-free confidence that sorts answers into decided, review and escalated.
- **Reproducible, and the latency came from the GPU.** The first run landed on a 46 GB A6000,
  where the models were reloaded for every question (~160 s per question). A re-run on an H200
  with all three models resident (`evaluation/broker-heldout-80gb-2026-12-30/`) gave the same
  accuracies within 1–2 questions per cell (Wikidata decided 0.80, GOLEM 3/3 0.71), with these
  latencies (p50 / p90):

  | | per question | slowest model | before the models (Wikidata linking) |
  |---|---|---|---|
  | golem | 10 / 23 s | 10 / 23 s | 0.2 / 0.6 s |
  | wikidata | 29 / 47 s | 13 / 19 s | **16 / 30 s** |

  On Wikidata more than half the time went into entity linking: about 54 `wbsearchentities`
  calls per question (about 17 for the question itself, the rest for its 3 few-shot examples),
  one after another, before any model is called. Two changes address this, without changing
  the candidates or the prompts:
  - `WikidataLinker` now runs a question's searches in parallel (`--link-concurrency`, default
    3). Request starts stay ≥ 0.2 s apart, so it never sends more than 5 requests per second.
    `1` restores the serial behaviour.
  - `n4c-decision-broker link-cache` pre-fills the search cache for the whole few-shot pool.
    It runs serially by default, because it is bulk traffic. A search that keeps failing is
    skipped and searched live later. A 429 doubles the spacing between requests, up to 2 s.
    Only the question then has to be linked: estimated 3–4 s instead of 16 s. This has not
    been measured on the cluster yet. Here qwen3.8 is the slowest model, but only by a
  few seconds. Its 50–100 s in the eval-linked/eval-schema runs, with one model per GPU, are
  still unexplained, probably the node.
- **Some votes were lost to endpoint errors.** 11 of about 1050 queries (~1%) got HTTP 429 or
  502, which cost a vote each. The ensemble now retries rate limits, 5xx and
  connection errors with backoff (`query_retries`, `Retry-After` honoured). Query errors, the
  server's own timeout and read timeouts stay final.

## Docker

```bash
export N4C_BROKER_API_KEYS=$(python3 -c "import secrets;print(secrets.token_urlsafe(32))")
docker compose up --build        # broker on :8787, Ollama expected on the host
```

The image runs as a non-root user, persists the audit log/cache in the `broker-audit`
volume and reaches Ollama through `OLLAMA_HOST` (default `http://host.docker.internal:11434`).
Without `N4C_BROKER_API_KEYS` the container refuses to start.
Plain Docker: `docker run -p 8787:8787 -e N4C_BROKER_API_KEYS=... n4c-decision-broker`.

## License

MIT — see [LICENSE](LICENSE).

## Model evaluation on a Slurm cluster

Compares candidate Ollama models on text-to-SPARQL (Spider4SPARQL dev, GOLEM, QALD-10/9-plus;
700 sampled questions) to build the per-query model-quality table the broker's recommendations
are evaluated against. Everything runs in user space; no root needed.

```bash
git clone https://github.com/jmschnei/n4c-decision-broker && cd n4c-decision-broker
export N4C_WORK=/path/to/shared/scratch/n4c      # ~100 GB free, visible from all nodes

bash slurm/setup.sh                              # once, WITH internet (login node):
                                                 # venv, Ollama, 7 models (~80 GB), datasets
bash slurm/submit.sh --partition gpu --time 03:00:00 --max-parallel 8
```

`submit.sh` launches an array job (models x shards, one GPU each) and a scoring job that
starts when the array ends. Useful options: `--shards N`, `--models "m1 m2"`, `--run-name`,
`--account`, `--gres gpu:a100:1`, `--limit 20` (smoke test), `--dry-run`, `--execute`
(also run GOLEM/QALD queries on public endpoints; needs internet, see `tools/eval/score.py`).
Re-running the same command resumes unfinished work. Results: `$N4C_WORK/results/<run>/scores/`
(`summary.md`, `summary.json`, `item_scores.jsonl`).

Execution accuracy:

- **Spider4SPARQL** runs offline on its materialized KGs (downloaded by `setup.sh` to
  `datasets/raw/spider4sparql_kg`, loaded into Oxigraph). The scoring job uses them
  automatically. 252/300 sampled items are executable; the KGs ship with `orchestra.ttl` empty
  and `wta_1.ttl` truncated, and those items are reported as `exec_excluded`.
- **QALD (Wikidata)** needs a User-Agent with contact info, or WDQS answers 403 and `score.py`
  aborts: `export N4C_EVAL_USER_AGENT='n4c-eval/0.1 (mailto:you@institution)'`.
- Check which gold queries are executable (and pre-fill the cache) before the GPUs are done:

```bash
python3 -I tools/eval/score.py --data datasets/normalized --gold-only --execute \
    --spider-kg datasets/raw/spider4sparql_kg --out results/gold
# copy results/gold/exec_cache.jsonl to $N4C_WORK/results/<run>/scores/ to reuse it
```

Routing (which model per question), fitted on `calibration` and evaluated on `test`:

```bash
python3 -I tools/eval/route.py --data datasets/normalized \
    --scores evaluation/eval-2026-12-04/item_scores.jsonl --out results/routing
```

It compares fixed models, per-source / per-(source, language) tables, a logistic router on
question-text features, a cascade (next model when a query returns nothing), cross-model voting
on the returned results, and the oracle, with a latency penalty (`--lam`) and paired-bootstrap
CIs against the best single model. `--predictions` scores an external router (e.g. the broker's
own recommendations). Result for eval-2026-12-04: `evaluation/eval-2026-12-04/routing/`.

Entity linking for QALD (Wikidata). Models rarely know Wikidata IDs by heart, so `link.py`
searches Wikidata labels for spans of each question (and of the few-shot examples) and
`generate.py --links` lists the candidates in the prompt, plus a short table of common
IDs. Gold queries are read only to report candidate recall. Run it once with internet, copy
`links.jsonl` to the cluster, then submit:

```bash
export N4C_EVAL_USER_AGENT='n4c-eval/0.1 (mailto:you@institution)'
python3 -I tools/eval/link.py --data datasets/normalized      # -> links.jsonl (+ search cache)
bash slurm/submit.sh --run-name eval-linked --sources "qald10,qald9plus" --links --execute
python3 -I tools/eval/compare.py --base evaluation/eval-2026-12-04/item_scores.jsonl \
    --new evaluation/eval-linked-2026-12-08/item_scores.jsonl --out results/compare.md
```

Result (`evaluation/eval-linked-2026-12-08/`, about 185 executable QALD questions per model):
the right entity is among the candidates for 70% of questions and the right property for
about 80%. QALD execution accuracy goes from 0.10–0.12 to 0.30–0.34 for all three models
(qwen3.8:27b +0.24 [+0.17, +0.30]), in German as much as in English. Voting across the three
models adds +0.04 [+0.005, +0.08] (0.38). When all three return the same non-empty result
(30% of questions), that answer is correct 72% of the time.

Schema context for GOLEM. Without it, models invent predicates (`golem:description`,
`golem:character`). `generate.py --schema` (`submit.sh --schema`) adds the GOLEM predicates
and the values of its categorical ones (rating, content warning, status, ...) to the system
prompt. They were read from the endpoint, not from the gold queries:

```bash
bash slurm/submit.sh --run-name eval-schema --sources golem --schema --execute
```

Result (`evaluation/eval-schema-2026-12-08/`, 199 GOLEM questions per model): execution
accuracy goes from 0.20–0.21 to 0.32–0.36 for all three models (qwen3-coder:30b +0.15
[+0.10, +0.20], 30 fixed / 0 broken), in Spanish as much as in English. Empty results drop
by more than half, at about +0.4 s latency. qwen3-coder:30b is the best GOLEM model (0.36,
2.6 s median). The remaining ceiling is GOLEM's answer format. "What is X about?"
questions (32% of the sample) expect six fixed columns (series, collection, warning, romantic
category, keywords, summary) and no model matches that format in any run. Without those
questions, accuracy with the schema is 0.47–0.53. For the same reason, voting adds nothing
on GOLEM (+0.005 [−0.03, +0.04]; oracle 0.39), and agreement between all three models is a
weaker confidence signal than on QALD (0.54 vs 0.72). The decided/review thresholds should
therefore be calibrated per source.

### Pyxis/Enroot clusters: build the image once

Ollama is installed **into a container image** instead of the setup step:

```bash
BASE=/enroot/nvcr.io_nvidia_pytorch_23.12-py3.sqsh
bash slurm/build_image.sh --base $BASE --out /netscratch/$USER/n4c-eval.sqsh --partition <partition>
```

This starts the base image with Pyxis (`--container-save`, `--container-remap-root`), runs
`docker/install_in_image.sh` (Ollama into `/usr/local` with checksum check + `httpx`, `rdflib`)
and saves the `.sqsh`. Without Pyxis' save option, build it with Docker elsewhere
(`docker build -f docker/Dockerfile.eval -t n4c-eval .`, then `enroot import -o ... dockerd://n4c-eval`).
Models (~80 GB) are not baked in; they go to `$N4C_WORK/ollama_models`:

```bash
IMG=/netscratch/$USER/n4c-eval.sqsh
C="--container-image=$IMG --container-workdir=`pwd` --container-mounts=/netscratch/$USER:/netscratch/$USER,`pwd`:`pwd`"
srun -p <partition> --cpus-per-task=4 --mem=16G --time=06:00:00 $C --export=ALL bash slurm/setup.sh  # models + data
bash slurm/submit.sh --partition <partition> --container-image $IMG [--container-mounts "/ds:/ds:ro"]
```

`setup.sh` detects the Ollama and Python libraries of the image and skips installing them.

If the login node forbids heavy work: `sbatch --partition=<internet-partition> slurm/setup.sbatch`.
Needs NVIDIA GPUs with >= 24 GB for the 30B models (`OLLAMA_FLAVOR=rocm` for AMD).

## Robustness

- **Retries:** the client retries connection errors and HTTP 408/425/429/5xx with exponential
  backoff + jitter (`max_retries=3`, honours `Retry-After`); 4xx errors are not retried.
- **Parallel batch:** `broker.batch(records, questions, max_workers=4)` /
  `batch --workers N`; order is preserved and one failing record becomes an `error`
  response instead of aborting the batch.
- **Fallback:** errors inside an escalation backend never break the flow
  (counted in `metrics()["fallback_errors"]`).

## Threshold calibration

```bash
n4c-decision-broker calibrate --labeled examples/labeled.example.json \
    --questions-file examples/questions.example.json     # live Nimble; saves raw observations
n4c-decision-broker calibrate --from-observations audit/calibration_observations.json \
    --target-auto 0.9 --target-review 0.75               # recompute offline, no model calls
```

Reports per-tier accuracy, ECE and a recommended `QuestionPolicy`. Thresholds are the
lowest confidence whose answers meet the target accuracy (`--target-auto`,
`--target-review`, backed by `--min-support` answers). `examples/labeled.example.json`
is a small illustrative set (38 records) — **use your own labeled NFDI4Culture records**
before adopting the thresholds.

## Differences vs. hosted Jev

- **No `box` questions** (rejected with a clear error); only `choice`, `score`, `noul`.
- **`confidence` is entropy-based** (`1 - H(p)/ln N`) and measures how concentrated the
  distribution is, **not calibrated correctness**. Re-tune `auto_threshold` /
  `review_threshold` on labeled NFDI4Culture records before trusting the defaults.
- Local inference: no per-token cost (`cost_estimate_usd` is 0 unless you set `cost_usd_per_btok`).

## Decision policy

`QuestionPolicy` (defaults are conservative and configurable per request):

- **Choice / Score**: `confidence >= auto_threshold` (0.85) → `decided`;
  `>= review_threshold` (0.5) → `review`; below → `escalated`.
- **Noul**: `p >= noul_yes` (0.7) → `yes`; `p <= noul_no` (0.3) → `no`;
  in between → `review` (or `escalated` if closer to 0.5).

`escalated` questions go to the configured `EscalationBackend`:

- `HoldBackend` (default): no automated action — answer is `None`, status `escalated`,
  your app routes it to a human.
- `LLMFallbackBackend`: asks an OpenAI-compatible chat endpoint for a second opinion;
  the result is marked `calibrated: false` and `source: "fallback_llm"`, and the
  original original answer is preserved under `primary`.

## Tests

```bash
.venv/bin/pytest -q
```

Tests run fully offline (`FakeJev` deterministic stand-in + `httpx.MockTransport`).
