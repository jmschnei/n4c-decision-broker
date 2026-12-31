#!/usr/bin/env bash
#SBATCH --job-name=n4c-links
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
# CPU only, needs internet. Pre-fills the broker run's Wikidata search cache with every QALD
# few-shot example, EXCEPT the held-out questions the broker will answer: in production questions
# are new, so their own searches must not be cached or the measured latency would be too low.
# Submitted by `slurm/submit_broker.sh --warm-links` before broker.sbatch (same RESULTS dir).
# ~1400 examples x ~17 searches (fewer: shared spans), serial, at most 5 requests/s: one to two
# hours the first time; resumable (re-submit: cached searches are skipped).
# 64 GB although the job itself needs little: with --container-image, enroot unpacks the whole
# image inside the job's memory limit (in RAM on some nodes): 4 and 16 GB got it OOM-killed.
# Override with SBATCH_MEM_PER_NODE=... if your CPU partition caps memory lower.
set -euo pipefail
export N4C_ROOT="${N4C_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}}"
export N4C_RUN_NAME="${N4C_RUN_NAME:-broker}"
if [ -n "${N4C_CONTAINER_IMAGE:-}" ] && [ -z "${N4C_IN_CONTAINER:-}" ]; then
  # shellcheck source=slurm/config.sh
  source "$N4C_ROOT/slurm/config.sh"
  exec srun "${CONTAINER_ARGS[@]}" --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" \
    --export=ALL,N4C_IN_CONTAINER=1 bash "$N4C_ROOT/slurm/link_cache.sbatch"
fi
# shellcheck source=slurm/config.sh
source "$N4C_ROOT/slurm/config.sh"

[ -n "${N4C_EVAL_USER_AGENT:-}" ] || { echo "ERROR: set N4C_EVAL_USER_AGENT (Wikidata refuses agents without contact info)"; exit 1; }
curl -fsS -m 30 -A "$N4C_EVAL_USER_AGENT" -o /dev/null \
  "https://www.wikidata.org/w/api.php?action=wbsearchentities&search=Berlin&language=en&format=json" \
  || { echo "ERROR: no access to Wikidata from $(hostname): this job needs internet"; exit 1; }
BLIB="$WORK/pylib_broker"
export PYTHONPATH="$N4C_ROOT:$BLIB"
if ! "$PY" -c "import pydantic, httpx; assert int(pydantic.VERSION.split('.')[0]) >= 2" 2>/dev/null; then
  "$PY" -m pip install -q --upgrade --target "$BLIB" "pydantic>=2.7" || { echo "ERROR: could not install pydantic"; exit 1; }
fi

mkdir -p "$RESULTS"
HELDOUT="$RESULTS/heldout.jsonl"   # same selection as broker.sbatch (seeded)
[ -f "$HELDOUT" ] || "$PY" -I "$N4C_ROOT/tools/eval/heldout.py" --data "$DATA_NORM" \
  --n "${N4C_HELDOUT_N:-golem=150,qald10=100,qald9plus=100}" --out "$HELDOUT"
CACHE="$RESULTS/wikidata_search_cache.jsonl"
[ -f "$CACHE" ] || { [ -f "$DATA_NORM/wikidata_search_cache.jsonl" ] && cp "$DATA_NORM/wikidata_search_cache.jsonl" "$CACHE"; } || true
"$PY" -m n4c_decision_broker.cli link-cache \
  --examples "$DATA_NORM/qald10.jsonl" --examples "$DATA_NORM/qald9plus.jsonl" --exclude "$HELDOUT" \
  --link-cache "$CACHE" --link-concurrency "${N4C_WARM_CONCURRENCY:-1}" --user-agent "$N4C_EVAL_USER_AGENT"
echo "== cache ready: $CACHE ($(wc -l < "$CACHE") searches)"
