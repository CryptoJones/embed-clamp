#!/usr/bin/env bash
# Dual-GPU sharded marker preprocessing, then restore services + ingest.
# Replaces the single-GPU autorun sweep: 3060 does shards 0,1,2 (~60%),
# 1080 does shards 3,4 (~40%) after the embedder is stopped to free its VRAM.
# Detached (setsid) so it survives SSH/reboot. Ends with SHARDRUN_DONE.
set -u
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus"
LOG=/home/akclark/pgpt/_shardrun.log
exec >>"$LOG" 2>&1
ts(){ date +%H:%M:%S; }
PY=/home/akclark/marker-venv/bin/python
PP=/home/akclark/pgpt/preprocess.py
MAN=/home/akclark/pgpt/.preprocess-manifest.tsv
G3060=GPU-2400d806-cea5-c683-f4ad-459c4a156986
G1080=GPU-72be24e0-0677-7518-5c1a-effc1b25f2ea
MD(){ find /home/akclark/pgpt/documents -name '*.md' | wc -l; }

echo "[$(ts)] ===== SHARDRUN START (pid $$) ====="

# 1. free the 1080 by stopping the embedder (not needed until ingest)
echo "[$(ts)] stopping llama-embed to free the 1080"
systemctl --user stop llama-embed
sleep 4

# 2. launch both sharded marker passes, pinned to each GPU
echo "[$(ts)] launching 3060 shards{0,1,2} + 1080 shards{3,4}"
CUDA_VISIBLE_DEVICES=$G3060 TORCH_DEVICE=cuda "$PY" "$PP" --device cuda \
  --nshards 5 --shards 0,1,2 --manifest-out "${MAN}.3060" \
  > /home/akclark/pgpt/_preprocess_3060.log 2>&1 &
P3060=$!
CUDA_VISIBLE_DEVICES=$G1080 TORCH_DEVICE=cuda "$PY" "$PP" --device cuda \
  --nshards 5 --shards 3,4 --manifest-out "${MAN}.1080" \
  > /home/akclark/pgpt/_preprocess_1080.log 2>&1 &
P1080=$!
echo "[$(ts)] 3060 pid=$P3060  1080 pid=$P1080"

wait $P3060; R3060=$?; echo "[$(ts)] 3060 done (exit $R3060). md=$(MD)"
wait $P1080; R1080=$?; echo "[$(ts)] 1080 done (exit $R1080). md=$(MD)"

# 3. merge the per-shard manifests back into the main one (dedup)
cat "$MAN" "${MAN}.3060" "${MAN}.1080" 2>/dev/null | sort -u > "${MAN}.merged" \
  && mv "${MAN}.merged" "$MAN"
echo "[$(ts)] manifest merged: $(wc -l < "$MAN") entries"

# 4. restore services: embedder (1080) + dolphin chat (3060)
echo "[$(ts)] restarting llama-embed + llama-dolphin"
systemctl --user start llama-embed
systemctl --user start llama-dolphin
for i in $(seq 1 45); do curl -s -m3 http://localhost:8082/v1/models >/dev/null 2>&1 && break; sleep 4; done
echo "[$(ts)] embed=$(systemctl --user is-active llama-embed) dolphin=$(systemctl --user is-active llama-dolphin)"

# 5. bulk-ingest everything into Qdrant (via PrivateGPT API :8001)
echo "[$(ts)] ===== STEP bulk-ingest ====="
python3 /home/akclark/pgpt/bulk-ingest.py
echo "[$(ts)] ingest finished (exit $?)"
PTS=$(curl -s -m5 http://127.0.0.1:6333/collections/zgptvector | python3 -c 'import sys,json;print(json.load(sys.stdin).get("result",{}).get("points_count","?"))' 2>/dev/null)
echo "[$(ts)] qdrant points: $PTS"
echo "[$(ts)] ===== SHARDRUN DONE (md total: $(MD)) ====="
echo SHARDRUN_DONE
