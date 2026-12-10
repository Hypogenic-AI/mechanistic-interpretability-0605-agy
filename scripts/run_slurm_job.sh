#!/bin/bash
set -euo pipefail

SCRIPT="$1"
DESCRIPTION="$2"
POLL_SEC="${3:-20}"

mkdir -p dsi-slurm-artifacts artifacts results

JOB_ID=$(sbatch --parsable --hold --chdir="$PWD" "$SCRIPT" | tail -n 1)
JOB_ID="${JOB_ID%%;*}"
SUBMITTED_AT_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
JOB_DIR="dsi-slurm-artifacts/$JOB_ID"
mkdir -p "$JOB_DIR"
echo "Submitted job $JOB_ID ($SCRIPT)"
scontrol release "$JOB_ID"

while true; do
  STATES=$(squeue -h -j "$JOB_ID" -o "%T" 2>/dev/null | sort -u | paste -sd, - || true)
  [ -z "$STATES" ] && break
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $JOB_ID states=$STATES"
  sleep "$POLL_SEC"
done

sleep 5
LINE=$(sacct -j "$JOB_ID" --format=State,ExitCode -P -n 2>/dev/null | head -n 1 || true)
SLURM_STATE=$(printf '%s' "$LINE" | cut -d"|" -f1)
EXIT_CODE=$(printf '%s' "$LINE" | cut -d"|" -f2)
SLURM_STATE="${SLURM_STATE:-UNKNOWN}"
EXIT_CODE="${EXIT_CODE:-unknown}"
case "$SLURM_STATE" in
  COMPLETED) STATUS="completed" ;;
  CANCELLED*) STATUS="cancelled" ;;
  TIMEOUT*) STATUS="timeout" ;;
  PREEMPTED*) STATUS="preempted" ;;
  FAILED|NODE_FAIL|OUT_OF_MEMORY) STATUS="failed" ;;
  *) STATUS="unknown" ;;
esac

cat > "$JOB_DIR/job.json" <<EOF
{
  "job_id": "$JOB_ID",
  "status": "$STATUS",
  "slurm_state": "$SLURM_STATE",
  "exit_code": "$EXIT_CODE",
  "script": "$SCRIPT",
  "description": "$DESCRIPTION",
  "submitted_at_utc": "$SUBMITTED_AT_UTC",
  "recorded_at_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF

echo "=== JOB $JOB_ID FINAL STATE: $SLURM_STATE ($EXIT_CODE) ==="
echo "--- STDOUT ---"
tail -n 120 "$JOB_DIR"/*.out 2>/dev/null || true
echo "--- STDERR ---"
tail -n 120 "$JOB_DIR"/*.err 2>/dev/null || true
[ "$STATUS" = "completed" ]
