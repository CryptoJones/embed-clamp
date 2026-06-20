#!/usr/bin/env bash
# After the in-progress bulk-ingest (871255) finishes: process the 9 newly-staged PDFs
# AND fix the 2 oversized-chunk docs, WITHOUT re-embedding the rest.
#  stop Dolphin (free 3060) -> marker the new PDFs -> split_oversize (bound chunks) ->
#  sync_manifest (mark already-ingested docs done at current hash) -> start Dolphin ->
#  bulk-ingest (now only the 2 failed + 9 new). Detached/setsid. Log: ~/pgpt/_newdocs.log
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus"
LOG=/home/akclark/pgpt/_newdocs.log
exec >>"$LOG" 2>&1
ts(){ date +%Y-%m-%dT%H:%M:%S; }
PGPTPY=/home/akclark/.local/share/uv/tools/private-gpt/bin/python
MKPY=/home/akclark/marker-venv/bin/python
GPU3060=GPU-2400d806-cea5-c683-f4ad-459c4a156986
echo "[$(ts)] watcher up (pid $$). waiting for current bulk-ingest (871255)..."
while kill -0 871255 2>/dev/null; do sleep 60; done
echo "[$(ts)] current ingest finished. stopping Dolphin to free the 3060..."
systemctl --user stop llama-dolphin; sleep 5
echo "[$(ts)] === marker sweep (converts only the 9 new PDFs; rest skip via sha) ==="
CUDA_VISIBLE_DEVICES=$GPU3060 TORCH_DEVICE=cuda $MKPY /home/akclark/pgpt/preprocess.py --device cuda
echo "[$(ts)] === split_oversize (bound any >8k atomic chunk; idempotent on existing) ==="
$PGPTPY /home/akclark/pgpt/split_oversize.py
echo "[$(ts)] === sync_manifest (skip already-ingested; avoid re-embed) ==="
$PGPTPY /home/akclark/pgpt/sync_manifest.py
echo "[$(ts)] === restart Dolphin ==="
systemctl --user start llama-dolphin
for i in $(seq 1 40); do curl -s -m3 http://localhost:8081/v1/models >/dev/null 2>&1 && break; sleep 4; done
echo "[$(ts)] dolphin active=$(systemctl --user is-active llama-dolphin)"
echo "[$(ts)] === bulk-ingest (only the 2 fixed + 9 new) ==="
python3 /home/akclark/pgpt/bulk-ingest.py
echo "[$(ts)] ingest exit $?. md total: $(find ~/pgpt/documents -name "*.md" | wc -l)"
PTS=$(curl -s -m5 http://127.0.0.1:6333/collections/zgptvector | python3 -c "import sys,json;print(json.load(sys.stdin)[\"result\"][\"points_count\"])" 2>/dev/null)
echo "[$(ts)] qdrant points: $PTS"
echo "[$(ts)] === NEWDOCS DONE ==="; echo NEWDOCS_DONE
