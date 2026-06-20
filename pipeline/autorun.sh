#!/usr/bin/env bash
# Autonomous completion of the RAG ingestion pipeline on pluto. Detached (setsid),
# so it survives the laptop rebooting / the SSH session closing. Logs to
# _autorun.log and ends with AUTORUN_DONE (or stops at a failed step).
set -u
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus"
LOG=/home/akclark/pgpt/_autorun.log
exec >>"$LOG" 2>&1
ts(){ date +%H:%M:%S; }
GPU3060=GPU-2400d806-cea5-c683-f4ad-459c4a156986
MD(){ find /home/akclark/pgpt/documents -name '*.md' | wc -l; }

echo "[$(ts)] === AUTORUN START (pid $$) ==="

# 1. wait for the in-flight pass to finish (so its manifest is saved)
echo "[$(ts)] waiting for in-flight preprocess to finish..."
while pgrep -f "preprocess.py" >/dev/null 2>&1; do sleep 30; done
echo "[$(ts)] in-flight preprocess clear. md so far: $(MD)"

# 2. final GPU sweep over ALL of documents_raw (idempotent: skips done, does the rest)
echo "[$(ts)] === STEP marker sweep (3060) over all documents_raw ==="
CUDA_VISIBLE_DEVICES=$GPU3060 TORCH_DEVICE=cuda \
  /home/akclark/marker-venv/bin/python /home/akclark/pgpt/preprocess.py --device cuda
echo "[$(ts)] sweep done. md total: $(MD)"

# 3. restart Dolphin (reclaim the 3060)
echo "[$(ts)] === STEP restart Dolphin ==="
systemctl --user start llama-dolphin
for i in $(seq 1 40); do curl -s -m3 http://localhost:8081/v1/models >/dev/null 2>&1 && break; sleep 4; done
echo "[$(ts)] dolphin active=$(systemctl --user is-active llama-dolphin)"

# 4. bulk-ingest everything (embed via the 1080 + sparse BM25 into Qdrant)
echo "[$(ts)] === STEP bulk-ingest ==="
python3 /home/akclark/pgpt/bulk-ingest.py
echo "[$(ts)] ingest finished (exit $?)"

# 5. record final vector count
PTS=$(curl -s -m5 http://127.0.0.1:6333/collections/zgptvector | python3 -c 'import sys,json;print(json.load(sys.stdin).get("result",{}).get("points_count","?"))' 2>/dev/null)
echo "[$(ts)] qdrant points: $PTS"
echo "[$(ts)] === AUTORUN DONE ==="
echo AUTORUN_DONE
