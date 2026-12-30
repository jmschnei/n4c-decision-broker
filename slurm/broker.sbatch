#!/usr/bin/env bash
#SBATCH --job-name=n4c-broker
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
# Validate the SPARQL broker end to end on held-out questions (see slurm/submit_broker.sh):
#   1. tools/eval/heldout.py      questions that were not in the evaluation sample
#   2. sparql-batch              the three models in one Ollama server, Wikidata linking, voting
#   3. tools/eval/score_broker.py accuracy per status / agreement level vs. the calibration
# Unlike generate.sbatch this job NEEDS INTERNET (GOLEM and Wikidata endpoints, Wikidata search).
# Resumable: re-submitting skips the questions already answered.
set -euo pipefail

export N4C_ROOT="${N4C_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
export N4C_RUN_NAME="${N4C_RUN_NAME:-broker}"
if [ -n "${N4C_CONTAINER_IMAGE:-}" ] && [ -z "${N4C_IN_CONTAINER:-}" ]; then
  # shellcheck source=slurm/config.sh
  source "$N4C_ROOT/slurm/config.sh"
  exec srun "${CONTAINER_ARGS[@]}" ${N4C_GRES:+--gres="$N4C_GRES"} --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" \
    --export=ALL,N4C_IN_CONTAINER=1 bash "$N4C_ROOT/slurm/broker.sbatch"
fi
# shellcheck source=slurm/config.sh
source "$N4C_ROOT/slurm/config.sh"

POLICY="${N4C_BROKER_POLICY:-$N4C_ROOT/evaluation/sparql_agreement_policy.json}"
# The models the policy was calibrated on (a different set makes its thresholds meaningless).
read -r -a BMODELS <<< "${N4C_BROKER_MODELS:-qwen3.8:27b glm-4.7-flash:latest qwen3-coder:30b}"
BWORKERS="${N4C_BROKER_WORKERS:-2}"   # questions in parallel; each sends one request to every model
HELDOUT_N="${N4C_HELDOUT_N:-golem=150,qald10=100,qald9plus=100}"
echo "== host=$(hostname) job=${SLURM_JOB_ID:-local} models=${BMODELS[*]} results=$RESULTS"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader \
  || echo "WARNING: no NVIDIA GPU visible (CPU inference will be very slow)"

# ---------------------------------------------------------------- checks (fail fast)
[ -n "${N4C_EVAL_USER_AGENT:-}" ] || { echo "ERROR: set N4C_EVAL_USER_AGENT='n4c-broker/0.1 (mailto:you@institution)' (Wikidata refuses agents without contact info)"; exit 1; }
[ -x "$OLLAMA_BIN" ] || { echo "Ollama not found: build the image (slurm/build_image.sh) or run slurm/setup.sh"; exit 1; }
[ -f "$DATA_NORM/eval_sample.jsonl" ] || { echo "datasets missing: run slurm/setup.sh first"; exit 1; }
[ -f "$POLICY" ] || { echo "policy file not found: $POLICY"; exit 1; }
for URL in "http://graph.golemlab.eu:8890/sparql?query=ASK%7B%7D" "https://query.wikidata.org/sparql?query=ASK%7B%7D" \
           "https://www.wikidata.org/w/api.php?action=wbsearchentities&search=Berlin&language=en&format=json"; do
  curl -fsS -m 30 -A "$N4C_EVAL_USER_AGENT" -H "Accept: application/sparql-results+json" -o /dev/null "$URL" \
    || { echo "ERROR: no access to $URL from $(hostname): this job needs internet (choose another partition)"; exit 1; }
done

# The broker package needs pydantic; evaluation images only have httpx. Install it once next to
# the repo (pip --target, like pyoxigraph in setup.sh) and put both on PYTHONPATH.
BLIB="$WORK/pylib_broker"
export PYTHONPATH="$N4C_ROOT:$BLIB"
if ! "$PY" -c "import pydantic, httpx; assert int(pydantic.VERSION.split('.')[0]) >= 2" 2>/dev/null; then
  echo "== installing pydantic into $BLIB"
  "$PY" -m pip install -q --upgrade --target "$BLIB" "pydantic>=2.7" \
    || { echo "ERROR: could not install pydantic (run once on a node with pip/internet)"; exit 1; }
fi
"$PY" -c "import n4c_decision_broker.sparql" || { echo "ERROR: cannot import n4c_decision_broker with $PY"; exit 1; }

# ---------------------------------------------------------------- Ollama with all models loaded
PORT=$((20000 + ${SLURM_JOB_ID:-$RANDOM} % 20000))
export OLLAMA_HOST="127.0.0.1:$PORT"
export OLLAMA_NUM_PARALLEL="$BWORKERS" OLLAMA_MAX_LOADED_MODELS="${#BMODELS[@]}" OLLAMA_KEEP_ALIVE=-1
export OLLAMA_SCHED_SPREAD=1   # with several GPUs (--gres gpu:2) place models on all of them
export OLLAMA_CONTEXT_LENGTH=8192
mkdir -p "$RESULTS/logs"
"$OLLAMA_BIN" serve > "$RESULTS/logs/ollama_${SLURM_JOB_ID:-local}.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true; wait $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do curl -fs "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 1; done
curl -fs "http://$OLLAMA_HOST/api/version" >/dev/null || { echo "ollama server did not start"; tail -n 30 "$RESULTS/logs/ollama_${SLURM_JOB_ID:-local}.log"; exit 1; }
TAGS="$(curl -fs "http://$OLLAMA_HOST/api/tags")"
for M in "${BMODELS[@]}"; do
  echo "$TAGS" | grep -q "\"name\":\"$M\"" || { echo "model $M not in $OLLAMA_MODELS: run slurm/setup.sh first"; exit 1; }
  curl -fs -m 900 "http://$OLLAMA_HOST/api/chat" -d "{\"model\":\"$M\",\"stream\":false,\"think\":false,\"options\":{\"num_predict\":1},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}" >/dev/null \
    || echo "WARNING: warm-up of $M failed"
done
# All models must stay resident: if they do not fit in GPU memory, Ollama unloads and reloads them
# on every question (2026-12-23 run on one 46 GB A6000: ~160 s per question instead of ~30 s).
PS="$(curl -fs "http://$OLLAMA_HOST/api/ps" || echo '{}')"
FIT=0
echo "$PS" | "$PY" -I -c '
import json, sys
want = sys.argv[1:]
loaded = {m["name"]: m for m in json.load(sys.stdin).get("models", [])}
ok = True
for name in want:
    m = loaded.get(name)
    if m is None:
        print(f"   {name}: NOT LOADED"); ok = False
    else:
        vram = m.get("size_vram", 0)
        gpu = vram / max(1, m.get("size", 1))
        print(f"   {name}: {vram / 2**30:.1f} GB on GPU ({gpu:.0%})")
        ok = ok and gpu > 0.99
sys.exit(0 if ok else 1)' "${BMODELS[@]}" && FIT=1
if [ "$FIT" != 1 ]; then
  echo "WARNING: the ${#BMODELS[@]} models do not all fit in GPU memory: every question will reload models"
  echo "         (very slow). Use one 80 GB GPU or --gres gpu:2. N4C_BROKER_REQUIRE_FIT=1 aborts here."
  [ "${N4C_BROKER_REQUIRE_FIT:-0}" = 1 ] && exit 1
fi

# ---------------------------------------------------------------- 1. held-out questions
HELDOUT="$RESULTS/heldout.jsonl"
if [ ! -f "$HELDOUT" ]; then
  "$PY" -I "$N4C_ROOT/tools/eval/heldout.py" --data "$DATA_NORM" --n "$HELDOUT_N" --out "$HELDOUT"
fi
INPUT="$HELDOUT"
if [ -n "${N4C_LIMIT:-}" ]; then  # smoke test: the first N questions of every source
  INPUT="$RESULTS/heldout.limit$N4C_LIMIT.jsonl"
  "$PY" -I -c "
import json, sys, collections
seen = collections.Counter()
for line in open(sys.argv[1], encoding='utf-8'):
    r = json.loads(line); seen[r['source']] += 1
    if seen[r['source']] <= int(sys.argv[2]): sys.stdout.write(line)" "$HELDOUT" "$N4C_LIMIT" > "$INPUT"
fi

# ---------------------------------------------------------------- 2. the broker
# Search cache of this run: seeded with the evaluation's searches (and, with --warm-links, all
# few-shot examples except the questions to answer: slurm/link_cache.sbatch); new ones appended.
CACHE="$RESULTS/wikidata_search_cache.jsonl"
[ -f "$CACHE" ] || { [ -f "$DATA_NORM/wikidata_search_cache.jsonl" ] && cp "$DATA_NORM/wikidata_search_cache.jsonl" "$CACHE"; } || true
EXAMPLES=()
for S in golem qald10 qald9plus; do EXAMPLES+=(--examples "$DATA_NORM/$S.jsonl"); done
"$PY" -m n4c_decision_broker.cli sparql-batch \
  --sparql-models "${BMODELS[*]}" --sparql-policy "$POLICY" ${EXAMPLES[@]+"${EXAMPLES[@]}"} \
  --shots "$SHOTS" --user-agent "$N4C_EVAL_USER_AGENT" --link-cache "$CACHE" \
  --link-concurrency "${N4C_LINK_CONCURRENCY:-3}" \
  --input "$INPUT" --out "$RESULTS/decisions.jsonl" --workers "$BWORKERS" \
  --audit-log "$RESULTS/audit.jsonl" \
  || echo "WARNING: some questions failed (see above); they are retried when you re-submit"

# ---------------------------------------------------------------- 3. score
"$PY" -I "$N4C_ROOT/tools/eval/score_broker.py" --rows "$INPUT" --decisions "$RESULTS/decisions.jsonl" \
  --policy "$POLICY" --out "$RESULTS/scores"
echo "== report: $RESULTS/scores/report.md"
