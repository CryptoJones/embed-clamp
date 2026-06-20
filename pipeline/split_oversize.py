#!/usr/bin/env python3
"""split_oversize.py - make every .md safe for the embedder context window.

marker sometimes emits one giant unbroken run (a mangled table / code dump with no
sentence punctuation), which becomes a single NLTK "sentence" larger than the embedder
ctx (8192 tok) -> PrivateGPT 500s and the whole doc fails to ingest. This pass slices any
oversized sentence into LIMIT-char pieces rejoined with " .\n\n" (a boundary Punkt honors),
so no atomic chunk exceeds the window. Idempotent: only files that actually change are
rewritten. Run AFTER marker (preprocess.py), BEFORE bulk-ingest.py.

  split_oversize.py [docs_dir]      # default /home/akclark/pgpt/documents
"""
import sys, glob, os
from nltk.tokenize import PunktSentenceTokenizer

LIMIT = 6000  # chars; a token is >=1 char so <=6000 tok << 8192 ctx, even for symbol runs
tok = PunktSentenceTokenizer()

def fix_text(text):
    out, changed = [], False
    for s in tok.tokenize(text):
        if len(s) <= LIMIT:
            out.append(s)
        else:
            changed = True
            out.append(" .\n\n".join(s[i:i+LIMIT] for i in range(0, len(s), LIMIT)))
    return (" ".join(out), changed)

def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "/home/akclark/pgpt/documents"
    n_changed = 0
    for p in sorted(glob.glob(os.path.join(root, "**", "*.md"), recursive=True)):
        txt = open(p, encoding="utf-8", errors="ignore").read()
        fixed, changed = fix_text(txt)
        if changed:
            open(p, "w", encoding="utf-8").write(fixed)
            n_changed += 1
            print(f"  split oversized blocks: {os.path.basename(p)}")
    print(f"split_oversize: {n_changed} file(s) rewritten")

if __name__ == "__main__":
    main()
