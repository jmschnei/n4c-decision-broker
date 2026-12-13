#!/usr/bin/env bash
# Submit the SPARQL broker validation (slurm/broker.sbatch): held-out questions -> broker -> scores.
#
#   export N4C_EVAL_USER_AGENT='n4c-broker/0.1 (mailto:you@institution)'
#   bash slurm/submit_broker.sh [--partition P] [--gres gpu:1] [--time HH:MM:SS] [--account A]
#        [--run-name broker] [--workers 2] [--n golem=150,qald10=100,qald9plus=100] [--limit N]
#        [--models "qwen3.8:27b glm-4.7-flash:latest qwen3-coder:30b"] [--policy FILE]
#        [--container-image IMG.sqsh] [--container-mounts "/ds:/ds:ro"] [--dry-run]
#
# The node needs internet and GPU memory for the three models at once (~60 GB: one 80 GB GPU,
# or --gres gpu:2). --limit N runs only N questions per source (smoke test, ~minutes).
set -euo pipefail
export N4C_ROOT="${N4C_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

PARTITION="" GRES="gpu:1" TIME="12:00:00" ACCOUNT="" DRY=0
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
    --container-image) export N4C_CONTAINER_IMAGE=$2; shift 2 ;;
    --container-mounts) export N4C_CONTAINER_MOUNTS=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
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
CMD=(sbatch --parsable --export=ALL --chdir "$N4C_ROOT" --gres "$GRES" --time "$TIME"
     --output "$LOGS/broker_%j.out")
[ -n "$PARTITION" ] && CMD+=(--partition "$PARTITION")
[ -n "$ACCOUNT" ] && CMD+=(--account "$ACCOUNT")
CMD+=("$N4C_ROOT/slurm/broker.sbatch")
echo "results: $RESULTS"
if [ "$DRY" = 1 ]; then echo "[dry-run] ${CMD[*]}"; exit 0; fi
ID=$("${CMD[@]}")
cat <<MSG
submitted: broker validation job $ID
  watch:    squeue -u \$USER           tail -f $LOGS/broker_$ID.out
  progress: wc -l $RESULTS/decisions.jsonl
  results:  $RESULTS/scores/report.md
  cancel:   scancel $ID
  resume:   re-run the same command: answered questions are skipped
MSG
