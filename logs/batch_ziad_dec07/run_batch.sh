#!/bin/bash
# Post-process every Ziad VRS on the USB, health-check it, append the healthy ones to a fresh
# ../imitate_aria/datasets/imitate-aria (old one moved to imitate-aria.bak_dec06), then drop their videos.
# Flagged recordings keep their full output (not appended). Never pushes.
cd "$(dirname "$0")/../.."
B=logs/batch_ziad_dec07; O=output/ziad_batch; SRC=/media/sebas/USB/ziad_demos
ROOT=../imitate_aria/datasets/imitate-aria; BAK=../imitate_aria/datasets/imitate-aria.bak_dec06
mkdir -p $B/runs $O
: > $B/stats.jsonl; : > $B/failed.txt; : > $B/appended.txt
if [ -d "$ROOT" ] && [ ! -e "$BAK" ]; then mv "$ROOT" "$BAK"; echo "moved old dataset to $BAK"; fi
for v in $(ls $SRC/Ziad_*.vrs | sort -V); do
  s=$(basename "$v" .vrs)
  echo "=== $s $(date +%T)"
  if [ -f output/ziad/$s/${s}_aina.npz ] && [ ! -d $O/$s ]; then cp -r output/ziad/$s $O/; echo "  reused earlier run"
  elif ! uv run python packages/data/post_process.py --vrs "$v" --out-dir $O > $B/runs/$s.log 2>&1; then
    echo "$s" >> $B/failed.txt; echo "  FAILED: $(tail -1 $B/runs/$s.log)"; continue
  fi
  j=$(uv run python $B/health.py $O/$s/${s}_aina.npz --full) || { echo "$s (health)" >> $B/failed.txt; continue; }
  echo "$j" >> $B/stats.jsonl
  if echo "$j" | grep -q '"healthy": true'; then
    if uv run python packages/data/log.py --append $O/$s --root $ROOT >> $B/dataset.log 2>&1; then
      echo "$s" >> $B/appended.txt; rm -f "${O:?}"/"${s:?}"/*.mp4; echo "  healthy, appended"
    else echo "  healthy but APPEND FAILED (see dataset.log), output kept"; fi
  else
    echo "  FLAGGED: $(echo "$j" | python3 -c 'import json,sys; print("; ".join(json.load(sys.stdin)["flags"]))'), output kept"
  fi
done
uv run python $B/summarize.py $O > /dev/null
echo "=== done $(date +%T): $(wc -l < $B/appended.txt) appended, $(wc -l < $B/failed.txt) failed"
