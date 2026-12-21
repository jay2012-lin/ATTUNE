#!/bin/bash
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/envs/conda/balrog312/bin/python   # Python 3.12 (10-21 security upgrade; was envs/conda/balrog, 3.10)
RUN=$ROOT/envs/games_run; LOGS=$ROOT/envs/logs/games
mkdir -p $RUN $LOGS
CMD=${1:-status}; DOMAIN=${2:-}
case $DOMAIN in
  crafter) DEF=16000;; babaisai) DEF=16050;; minihack) DEF=16100;; "") DEF=0;;
  *) echo "unknown domain $DOMAIN"; exit 1;;
esac

case $CMD in
start)
  N=${3:-4}; BASE=${4:-$DEF}
  for i in $(seq 0 $((N-1))); do
    port=$((BASE+i)); pidf=$RUN/${DOMAIN}_$port.pid
    if [ -f $pidf ] && kill -0 $(cat $pidf) 2>/dev/null; then echo "$DOMAIN :$port already running (pid $(cat $pidf))"; continue; fi
    tmp=$RUN/tmp/${DOMAIN}_$port; rm -rf $tmp; mkdir -p $tmp   # NLE copies its data dir to TMPDIR
    TMPDIR=$tmp OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy PYTHONUNBUFFERED=1 \
      nohup $PY -W ignore $ROOT/rsigui/envs/games_server.py --domain $DOMAIN --port $port \
      > $LOGS/${DOMAIN}_$port.log 2>&1 &
    echo $! > $pidf
  done
  for i in $(seq 0 $((N-1))); do
    port=$((BASE+i))
    for t in $(seq 1 60); do curl -sf -m 2 localhost:$port/health >/dev/null && break; sleep 1; done
    curl -sf -m 2 localhost:$port/health >/dev/null && echo "$DOMAIN :$port ready (pid $(cat $RUN/${DOMAIN}_$port.pid))" \
      || echo "$DOMAIN :$port NOT ready (see $LOGS/${DOMAIN}_$port.log)"
  done;;
stop)
  for pidf in $RUN/${DOMAIN}_*.pid; do
    [ -f "$pidf" ] || continue
    port=$(basename $pidf .pid); port=${port##*_}
    if [ -n "${3:-}" ]; then BASE=${4:-$DEF}; { [ $port -lt $BASE ] || [ $port -ge $((BASE+$3)) ]; } && continue; fi
    pid=$(cat $pidf)
    if ps -o args= -p $pid 2>/dev/null | grep -q "games_server.py --domain $DOMAIN --port $port"; then
      kill $pid && echo "stopped $DOMAIN :$port (pid $pid)"
    fi
    rm -f $pidf; rm -rf $RUN/tmp/${DOMAIN}_$port
  done;;
status)
  for pidf in $RUN/${DOMAIN}*.pid; do
    [ -f "$pidf" ] || continue
    name=$(basename $pidf .pid); port=${name##*_}; pid=$(cat $pidf)
    if curl -sf -m 2 localhost:$port/health >/dev/null; then st=up; else st=DOWN; fi
    echo "$name pid=$pid $st"
  done;;
*) echo "usage: $0 start|stop|status DOMAIN [N] [BASE_PORT]"; exit 1;;
esac
