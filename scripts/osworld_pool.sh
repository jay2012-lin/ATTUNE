#!/bin/bash
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/envs/conda/osworld312/bin/python   # Python 3.12 (10-21 security upgrade; was envs/conda/osworld, 3.10)
CMD=${1:-status}; FIRST=${2:-0}; LAST=${3:-7}; RAM=${4:-4G}; CPUS=${5:-4}
LOGS=$ROOT/envs/logs; mkdir -p "$LOGS"
PIDS=$ROOT/envs/osworld/pids; mkdir -p "$PIDS"

stop_one() {
  local i=$1 pf=$PIDS/server_$1.pid
  if [ -f "$pf" ] && kill -0 "$(cat "$pf")" 2>/dev/null; then
    kill -TERM "$(cat "$pf")"
    for t in $(seq 1 30); do kill -0 "$(cat "$pf")" 2>/dev/null || break; sleep 1; done
    kill -0 "$(cat "$pf")" 2>/dev/null && kill -KILL "$(cat "$pf")"
  fi
  rm -f "$pf"
  docker rm -f -v rsigui_osw_$i >/dev/null 2>&1   # in case the server died without cleaning up
  rm -rf "$ROOT/envs/osworld/cache/vm$i"
}

case $CMD in
start)
  for i in $(seq "$FIRST" "$LAST"); do
    stop_one "$i"
    nohup "$PY" "$ROOT/scripts/osworld_server.py" --index "$i" --ram "$RAM" --cpus "$CPUS" \
      >"$LOGS/osworld_server_$i.log" 2>&1 &
    echo $! >"$PIDS/server_$i.pid"
    echo "started osworld server $i (pid $!) on :$((18000+i))"
  done
  for i in $(seq "$FIRST" "$LAST"); do
    for t in $(seq 1 120); do curl -sf -m 5 "localhost:$((18000+i))/health" | grep -q osworld && break; sleep 5; done
    curl -sf -m 5 "localhost:$((18000+i))/health" | grep -q osworld && echo "osworld $i ready" || echo "osworld $i NOT ready"
  done ;;
stop)
  for i in $(seq "$FIRST" "$LAST"); do stop_one "$i"; echo "stopped osworld $i"; done ;;
status)
  docker ps --filter name=rsigui_osw_ --format '{{.Names}}\t{{.Status}}\t{{.Size}}'
  for pf in "$PIDS"/server_*.pid; do
    [ -f "$pf" ] || continue
    i=${pf##*_}; i=${i%.pid}
    printf 'server %s pid %s: %s\n' "$i" "$(cat "$pf")" "$(curl -s -m 5 "localhost:$((18000+i))/health" || echo down)"
  done ;;
*) echo "usage: $0 start|stop|status FIRST LAST [RAM] [CPUS]"; exit 1 ;;
esac
