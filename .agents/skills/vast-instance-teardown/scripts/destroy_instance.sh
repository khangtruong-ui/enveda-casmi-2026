#!/bin/bash
# Destroy THIS Vast.ai instance and make sure it actually dies.
#
# Why: a single `sleep N && vastai destroy ...` sometimes has no effect (the
# command is lost when the agent session ends, the API call fails transiently,
# or the instance stays in "running"). So:
#   1. issue destroy immediately (no sleep),
#   2. start a detached watchdog that re-checks every INTERVAL seconds and
#      re-issues destroy WITHOUT sleeping first whenever the instance is still up.
#
# Usage:  bash destroy_instance.sh [grace_seconds=60] [interval_seconds=60] [max_tries=30]
#   grace_seconds: optional delay before the FIRST destroy (lets the agent finish
#                  printing its final message). The watchdog never sleeps before
#                  re-issuing destroy.
set -u
GRACE=${1:-60}; INTERVAL=${2:-60}; MAX=${3:-30}
: "${CONTAINER_ID:?CONTAINER_ID not set}"; : "${CONTAINER_API_KEY:?CONTAINER_API_KEY not set}"
VAST=$(command -v vastai || echo /opt/instance-tools/bin/vastai)
LOG=${TEARDOWN_LOG:-/tmp/vast_teardown.log}

nohup setsid bash -c "
  sleep $GRACE
  gone=0
  for i in \$(seq 1 $MAX); do
    echo \"[\$(date -Is)] try \$i: destroy $CONTAINER_ID\"
    $VAST destroy instance $CONTAINER_ID --api-key $CONTAINER_API_KEY 2>&1
    sleep $INTERVAL
    st=\$($VAST show instance $CONTAINER_ID --api-key $CONTAINER_API_KEY --raw 2>/dev/null \
         | python3 -c 'import sys,json; print(json.load(sys.stdin).get(\"actual_status\") or \"gone\")' 2>/dev/null || echo gone)
    echo \"[\$(date -Is)] status after try \$i: \$st\"
    # require two consecutive 'gone' readings so a transient API error can't end the watchdog early
    if [ \"\$st\" = gone ]; then gone=\$((gone+1)); [ \$gone -ge 2 ] && exit 0; else gone=0; fi
  done
" >> "$LOG" 2>&1 < /dev/null &
echo "teardown watchdog pid=$! (grace=${GRACE}s interval=${INTERVAL}s max=${MAX}); log: $LOG"
