#!/usr/bin/env bash
# Submit the SPARQL broker validation (slurm/broker.sbatch): held-out questions -> broker -> scores.
#
#   export N4C_EVAL_USER_AGENT='n4c-broker/0.1 (mailto:you@institution)'
#   bash slurm/submit_broker.sh [--partition P] [--gres gpu:1] [--time HH:MM:SS] [--account A]
#        [--run-name broker] [--workers 2] [--n golem=150,qald10=100,qald9plus=100] [--limit N]
#        [--models "qwen3.8:27b glm-4.7-flash:latest qwen3-coder:30b"] [--policy FILE]
#        [--container-image IMG.sqsh] [--container-mounts "/ds:/ds:ro"] [--dry-run]
#        [--warm-links [--cpu-partition P]] [--link-concurrency 3]
#
# The node needs internet and GPU memory for the three models at once (~60 GB: one 80 GB GPU,
# or --gres gpu:2). --limit N runs only N questions per source (smoke test, ~minutes).
# --warm-links first runs slurm/link_cache.sbatch (CPU, ~1 h): Wikidata links of all few-shot
# examples are then cached, so each question only links itself (lower latency, as in production).
set -euo pipefail
export N4C_ROOT="${N4C_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

PARTITION="" GRES="gpu:1" TIME="12:00:00" ACCOUNT="" DRY=0 WARM=0 CPU_PARTITION=""
while [ $# -gt 0 ]; do
  case "$1" in
    --partition) PARTITION=$2; shift 2 ;;   --gres) GRES=$2; shift 2 ;;
    --time) TIME=$2; shift 2 ;;             --account) ACCOUNT=$2; shift 2 ;;
    --run-name) export N4C_RUN_NAME=$2; shift 2 ;;
    --workers) export N4C_BROKER_WORKERS=$2; shift 2 ;;
    --n) export N4C_HELDOUT_N=$2; shift 2 ;;
    --limit) export N4C_LIMIT=$2; shift 2 ;;
    --models) export N4C_BROKER_MODELS=$2; shift 2 ;;
    --policy) export N4C_BROKER_POLICY=$2; shift 2 ;;
    --container-image)  # absolute: the job resolves paths from the repo root, not from here
      case "$2" in /*) export N4C_CONTAINER_IMAGE=$2 ;;
        *) export N4C_CONTAINER_IMAGE="$(cd "$(dirname "$2")" 2>/dev/null && pwd)/$(basename "$2")" ;; esac
      shift 2 ;;
    --container-mounts) export N4C_CONTAINER_MOUNTS=$2; shift 2 ;;
    --warm-links) WARM=1; shift ;;
    --cpu-partition) CPU_PARTITION=$2; shift 2 ;;
    --link-concurrency) export N4C_LINK_CONCURRENCY=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
done
export N4C_RUN_NAME="${N4C_RUN_NAME:-broker}" N4C_GRES="$GRES"
# shellcheck source=slurm/config.sh
source "$N4C_ROOT/slurm/config.sh"

[ -n "${N4C_EVAL_USER_AGENT:-}" ] || { echo "set N4C_EVAL_USER_AGENT='n4c-broker/0.1 (mailto:you@institution)' first"; exit 1; }
if [ "$DRY" = 0 ] && [ -n "${N4C_CONTAINER_IMAGE:-}" ]; then
  [ -f "$N4C_CONTAINER_IMAGE" ] || { echo "container image not found: $N4C_CONTAINER_IMAGE"; exit 1; }
fi
LOGS="$RESULTS/logs"; mkdir -p "$LOGS"
BASE=(sbatch --parsable --export=ALL --chdir "$N4C_ROOT")
[ -n "$ACCOUNT" ] && BASE+=(--account "$ACCOUNT")
LINK=("${BASE[@]}" --output "$LOGS/links_%j.out")
[ -n "${CPU_PARTITION:-$PARTITION}" ] && LINK+=(--partition "${CPU_PARTITION:-$PARTITION}")
LINK+=("$N4C_ROOT/slurm/link_cache.sbatch")
CMD=("${BASE[@]}" --gres "$GRES" --time "$TIME" --output "$LOGS/broker_%j.out")
[ -n "$PARTITION" ] && CMD+=(--partition "$PARTITION")
echo "results: $RESULTS"
if [ "$DRY" = 1 ]; then
  [ "$WARM" = 1 ] && echo "[dry-run] ${LINK[*]}"
  AFTER=""; [ "$WARM" = 1 ] && AFTER=" --dependency afterok:<link_job_id>"
  echo "[dry-run] ${CMD[*]}$AFTER $N4C_ROOT/slurm/broker.sbatch"
  exit 0
fi
if [ "$WARM" = 1 ]; then
  LINK_ID=$("${LINK[@]}")
  echo "submitted: link cache job $LINK_ID (tail -f $LOGS/links_$LINK_ID.out)"
  CMD+=(--dependency "afterok:$LINK_ID")
fi
CMD+=("$N4C_ROOT/slurm/broker.sbatch")
ID=$("${CMD[@]}")
cat <<MSG
submitted: broker validation job $ID
  watch:    squeue -u \$USER           tail -f $LOGS/broker_$ID.out
  progress: wc -l $RESULTS/decisions.jsonl
  results:  $RESULTS/scores/report.md
  cancel:   scancel $ID
  resume:   re-run the same command: answered questions are skipped
MSG
