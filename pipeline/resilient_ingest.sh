#!/usr/bin/env bash
# Resilient RAG backfill: ingest the remaining gap docs, surviving pgpt OOM-restarts.
# Each wave: wait for pgpt -> sync_manifest (marks done + reports coverage) -> if not
# complete, run bulk-ingest (which itself rides over pgpt restarts, failing only the
# docs attempted during the ~9s downtime). Loops until 258/258 or no progress.
set -uo pipefail
cd /home/akclark/pgpt
LOG=/home/akclark/pgpt/_resilient.log
ts(){ date +%H:%M:%S; }
wait_pgpt(){ for i in $(seq 1 60); do [ "$(curl -s -m4 -o /dev/null -w '%{http_code}' http://localhost:8001/health 2>/dev/null)" = 200 ] && return 0; sleep 3; done; }
prev=0; stall=0
echo "[$(ts)] resilient_ingest START" >> "$LOG"
for wave in $(seq 1 40); do
  wait_pgpt
  N=$(python3 sync_manifest.py 2>>"$LOG" | grep -oE '[0-9]+ docs in qdrant' | grep -oE '^[0-9]+')
  N=${N:-0}
  echo "[$(ts)] wave $wave: coverage $N/258" >> "$LOG"
  [ "$N" -ge 258 ] && { echo "[$(ts)] COMPLETE 258/258" >> "$LOG"; break; }
  if [ "$N" -le "$prev" ]; then stall=$((stall+1)); else stall=0; fi
  [ "$stall" -ge 2 ] && { echo "[$(ts)] no progress 2 waves; stopping at $N/258 (remaining likely non-size failures)" >> "$LOG"; break; }
  prev=$N
  python3 bulk-ingest.py >> "$LOG" 2>&1 || echo "[$(ts)] bulk-ingest wave $wave exited nonzero (pgpt restart?)" >> "$LOG"
done
echo "[$(ts)] resilient_ingest END" >> "$LOG"
