#!/bin/bash
SRC=/home/akclark/pgpt/_deferred_nonpdf
STAGE=/home/akclark/pgpt/_converted_pdf
LOG=/tmp/ebook_convert.log
RESULTS=/tmp/ebook_convert_results.tsv
mkdir -p "$STAGE"; : > "$LOG"; : > "$RESULTS"
ok=0; fail=0; n=0; total=$(find "$SRC" -maxdepth 1 -type f | wc -l)
cd "$SRC"
for f in *; do
  [ -f "$f" ] || continue
  n=$((n+1)); stem="${f%.*}"; out="$STAGE/$stem.pdf"
  echo "[$n/$total] $f" >> "$LOG"
  if /opt/calibre/ebook-convert "$f" "$out" >>"$LOG" 2>&1 && [ -s "$out" ] \
     && [ "$(head -c4 "$out")" = "%PDF" ]; then
    printf "OK\t%s\t%s\n" "$f" "$(stat -c%s "$out")" >> "$RESULTS"; ok=$((ok+1))
  else
    printf "FAIL\t%s\t0\n" "$f" >> "$RESULTS"; fail=$((fail+1)); rm -f "$out"
  fi
done
echo "=== CONVERSION DONE: ok=$ok fail=$fail total=$n ===" | tee -a "$LOG"
