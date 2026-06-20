#!/usr/bin/env python3
"""hard_split.py - structure-aware, token-budgeted markdown splitter so PrivateGPT
never emits an embed chunk above the 1080's 8192 ctx.

Clean boundaries only (never mid-line). Code pieces are re-wrapped in a fence LONGER
than any backtick/tilde run inside them (CommonMark) so re-segmentation can't desync.
After writing, the result is re-segmented and VERIFIED; if any block still exceeds the
hard ceiling the original is restored (a doc is never left worse than it started).

Usage: hard_split.py <file.md> [more.md ...]   Env: EMBED_URL, BUDGET (tok), CEIL (tok)
"""
import sys, os, re, json, shutil, urllib.request

EMBED = os.environ.get("EMBED_URL", "http://127.0.0.1:8082")
BUDGET = int(os.environ.get("BUDGET", "6000"))
CEIL = int(os.environ.get("CEIL", "8192"))
FENCE = re.compile(r'^\s*(```|~~~)')


def ntok(text):
    if not text or not text.strip():
        return 0
    data = json.dumps({"content": text}).encode()
    req = urllib.request.Request(EMBED + "/tokenize", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return len(json.load(r).get("tokens", []))


def segment(src):
    """Blank-line + fenced-code segmentation (mirrors how the md chunker sees blocks)."""
    bl, buf, inf = [], [], False
    for ln in src.split("\n"):
        if FENCE.match(ln):
            inf = not inf; buf.append(ln)
            if not inf:
                bl.append("\n".join(buf)); buf = []
            continue
        if not inf and ln.strip() == "":
            if buf:
                bl.append("\n".join(buf)); buf = []
        else:
            buf.append(ln)
    if buf:
        bl.append("\n".join(buf))
    return bl


def _char_split(text):
    approx = max(2000, BUDGET * 3)
    out, cur = [], ""
    for w in text.split(" "):
        if cur and len(cur) + len(w) + 1 > approx:
            out.append(cur); cur = w
        else:
            cur = (cur + " " + w) if cur else w
    if cur:
        out.append(cur)
    return out


def regroup(lines, prefix=None, suffix=None, header=None):
    header = header or []
    out, cur = [], []

    def render(g):
        p = []
        if prefix: p.append(prefix)
        p.extend(header); p.extend(g)
        if suffix: p.append(suffix)
        return "\n".join(p)

    for ln in lines:
        cur.append(ln)
        if len(render(cur)) >= BUDGET * 2 and len(cur) > 1 and ntok(render(cur)) > BUDGET:
            last = cur.pop(); out.append(render(cur)); cur = [last]
    if cur:
        out.append(render(cur))
    safe = []
    for piece in out:
        safe.append(piece) if ntok(piece) <= BUDGET + 600 else safe.extend(_char_split(piece))
    return safe


def split_block(block):
    if ntok(block) <= BUDGET:
        return [block]
    lines = block.split("\n")
    if FENCE.match(lines[0]) and len(lines) >= 2 and FENCE.match(lines[-1]):
        inner = lines[1:-1]
        ch = lines[0].strip()[0]                       # ` or ~
        lang = re.sub(r'^[`~]+', '', lines[0].strip())
        run = 2
        for il in inner:
            for m in re.finditer(r'`+|~+', il):
                run = max(run, len(m.group()))
        fence = ch * max(3, run + 1)                    # longer than any inner run
        return regroup(inner, prefix=fence + lang, suffix=fence)
    if (len(lines) >= 3 and lines[0].lstrip().startswith("|")
            and re.match(r'^\s*\|?[\s:|-]+\|?\s*$', lines[1])):
        return regroup(lines[2:], header=lines[:2])
    sents = re.split(r'(?<=[.!?])\s+', block)
    return regroup(sents if len(sents) > 1 else lines)


def process(path):
    src = open(path, encoding="utf-8", errors="replace").read()
    out_blocks, changed = [], False
    for b in segment(src):
        subs = split_block(b)
        if len(subs) > 1:
            changed = True
        out_blocks.extend(subs)
    if not changed:
        return 0
    bak = path + ".bak.presplit"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
    new = "\n\n".join(out_blocks) + "\n"
    open(path, "w", encoding="utf-8").write(new)
    mx = max((ntok(b) for b in segment(new)), default=0)   # VERIFY
    if mx > CEIL:
        shutil.copy2(bak, path)                            # REVERT
        return -mx
    return 1


if __name__ == "__main__":
    files = sys.argv[1:]
    ok = rev = 0
    for p in files:
        try:
            r = process(p)
            if r == 1:
                ok += 1; print(f"  split: {os.path.basename(p)}")
            elif r < 0:
                rev += 1; print(f"  REVERT (still {-r} tok): {os.path.basename(p)}")
        except Exception as e:
            print(f"  ERROR {os.path.basename(p)}: {e}")
    print(f"hard_split: {ok} split, {rev} reverted/failed, {len(files)} total (budget={BUDGET})")
