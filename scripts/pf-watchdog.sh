#!/usr/bin/env bash
# Keep a kubectl port-forward to a vLLM service alive. kubectl exits on stream errors,
# and sometimes stays up but stops forwarding; both are restarted.
#   scripts/pf-watchdog.sh <service> <local-port>
set -u
svc="$1"; port="$2"
while true; do
  kubectl port-forward "svc/$svc" "$port:80" &
  pid=$!
  sleep 5
  fails=0
  while kill -0 "$pid" 2>/dev/null; do
    if curl -s -m 5 -o /dev/null "http://127.0.0.1:$port/v1/models"; then
      fails=0
    else
      fails=$((fails + 1))
    fi
    if [ "$fails" -ge 3 ]; then
      echo "$(date '+%H:%M:%S') watchdog: $svc on $port not answering, restarting"
      kill "$pid" 2>/dev/null
      break
    fi
    sleep 10
  done
  wait "$pid" 2>/dev/null
  sleep 2
done
