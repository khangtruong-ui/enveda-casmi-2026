#!/bin/bash
# Print a line whenever one of the given Kaggle kernels changes status.
# Usage: bash phase6/scripts/watch_kernels.sh owner/slug1 owner/slug2 ...
declare -A last
while true; do
  for k in "$@"; do
    s=$(kaggle kernels status "$k" 2>&1 | tail -1 | sed 's/.*status //')
    [ "${last[$k]:-}" != "$s" ] && { echo "$(date -u +%H:%M) $k: $s"; last[$k]="$s"; }
  done
  sleep 120
done
