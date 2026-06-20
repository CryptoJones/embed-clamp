#!/usr/bin/env python3
"""sync_manifest.py - mark every doc already in Qdrant as DONE at its CURRENT .md hash.

After split_oversize rewrote many .md files, their sha256 changed, which would make
bulk-ingest needlessly re-embed docs already ingested. This records the current sha for
every (collection, file_name) present in Qdrant into .ingest-manifest.tsv, so bulk-ingest
SKIPS them and only does genuinely new / previously-failed docs. Run BEFORE bulk-ingest.
"""
import os, json, hashlib, urllib.request

DOCS="/home/akclark/pgpt/documents"
MAN="/home/akclark/pgpt/.ingest-manifest.tsv"
QDRANT="http://127.0.0.1:6333"

def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1<<20),b""): h.update(c)
    return h.hexdigest()

def post(path,body):
    req=urllib.request.Request(QDRANT+path,data=json.dumps(body).encode(),
        headers={"Content-Type":"application/json"})
    return json.load(urllib.request.urlopen(req,timeout=60))

def load(p):
    m={}
    if os.path.exists(p):
        for ln in open(p):
            x=ln.rstrip("\n").split("\t")
            if len(x)==3: m[(x[0],x[1])]=x[2]
    return m

# 1. distinct (collection,file_name) in qdrant
seen=set(); off=None; pages=0
while True:
    body={"limit":16384,"with_payload":["file_name","collection"],"with_vector":False}
    if off is not None: body["offset"]=off
    r=post("/collections/zgptvector/points/scroll",body)["result"]
    for pt in r["points"]:
        pl=pt["payload"]; fn=pl.get("file_name"); coll=pl.get("collection","default")
        if fn: seen.add((coll,fn))
    off=r.get("next_page_offset"); pages+=1
    if off is None or pages>200: break

# 2. record current sha for each present doc
man=load(MAN); n=0
for coll,fn in seen:
    path=os.path.join(DOCS, coll, fn)
    if os.path.exists(path):
        man[(coll,fn)]=sha256(path); n+=1
tmp=MAN+".tmp"
with open(tmp,"w") as f:
    for (c,a),d in sorted(man.items()): f.write(f"{c}\t{a}\t{d}\n")
os.replace(tmp,MAN)
print(f"sync_manifest: {len(seen)} docs in qdrant, {n} marked done at current hash; manifest now {len(man)} entries")
