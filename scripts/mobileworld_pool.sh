#!/bin/bash
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
IMAGE=${MW_IMAGE:-ghcr.io/tongyi-mai/mobile_world:latest}
MW=$ROOT/third_party/MobileWorld
LOGS=$ROOT/envs/logs/mobileworld; mkdir -p $LOGS
BASE=26800
AVD=/root/.android/avd/Pixel_8_API_34_x86_64.avd
AVD_TMPFS_CMD="set -e; mkdir -p /avd_orig; mount --bind $AVD /avd_orig;
  for f in /avd_orig/*; do [ \$(basename \$f) = snapshots ] || cp -a --sparse=always \$f /avd_ram/; done;
  ln -sfn /avd_orig/snapshots /avd_ram/snapshots; mount --bind /avd_ram $AVD;
  exec entrypoint.sh /bin/sh -c 'tail -f /var/log/emulator.log /var/log/server.log'"
CMD=${1:-status}; N=${2:-2}; FIRST=${3:-1}

case $CMD in
start)
  for i in $(seq $FIRST $((FIRST+N-1))); do
    name=rsigui_mw_$i; port=$((BASE+i))
    if docker inspect $name >/dev/null 2>&1; then echo "$name exists (use stop first)"; continue; fi
    if [ "${MW_AVD_TMPFS:-1}" = 1 ]; then extra=(--tmpfs /avd_ram:rw,exec,size=9g --entrypoint bash); cmd=(-c "$AVD_TMPFS_CMD")
    else extra=(); cmd=(); fi
    docker run -d --name $name --privileged --restart on-failure:3 \
      -p 127.0.0.1:$port:6800 \
      -v $MW/src:/app/service/src:ro -v $MW/.env:/app/service/.env:ro \
      --tmpfs /var/lib/docker:rw,exec,dev,suid,size=12g \
      --tmpfs /app/service/artifacts:rw,size=1g \
      "${extra[@]}" --label rsigui=mobileworld $IMAGE "${cmd[@]}" >/dev/null && echo "started $name on :$port"
    [ $i -lt $((FIRST+N-1)) ] && sleep 30   # stagger emulator boots
  done
  for i in $(seq $FIRST $((FIRST+N-1))); do
    port=$((BASE+i)); ok=0
    for t in $(seq 1 80); do
      curl -sf -m 10 -X POST localhost:$port/init -H 'content-type: application/json' \
        -d '{"device":"emulator-5554"}' >/dev/null && { ok=1; break; }
      sleep 10
    done
    [ $ok = 1 ] && echo "rsigui_mw_$i ready" || echo "rsigui_mw_$i NOT ready (docker logs rsigui_mw_$i)"
  done;;
stop)
  for i in $(seq $FIRST $((FIRST+N-1))); do
    name=rsigui_mw_$i
    docker inspect $name >/dev/null 2>&1 || continue
    docker logs --tail 200 $name > $LOGS/$name.last.log 2>&1
    docker rm -f -v $name >/dev/null && echo "removed $name"
  done;;
status)
  for name in $(docker ps -a --format '{{.Names}}' | grep -E '^rsigui_mw_[0-9]+$' | sort -V); do
    i=${name##*_}; port=$((BASE+i))
    st=$(docker inspect -f '{{.State.Status}}' $name); rw=$(docker inspect --size -f '{{.SizeRw}}' $name)
    h=$(curl -s -m 10 localhost:$port/health | tr -d '\n' | cut -c1-80)
    echo "$name :$port $st rw=$(awk -v b=$rw 'BEGIN{printf "%.2fGB", b/1e9}') health=${h:-down}"
  done;;
disk)
  for name in $(docker ps --format '{{.Names}}' | grep -E '^rsigui_mw_[0-9]+$' | sort -V); do
    echo "== $name rw=$(docker inspect --size -f '{{.SizeRw}}' $name)"
    docker exec $name sh -c 'cd /root/.android/avd/Pixel_8_API_34_x86_64.avd && for f in *.qcow2; do echo "$f apparent=$(du -b --apparent-size $f | cut -f1) alloc_kB=$(du -k $f | cut -f1)"; done;
      du -sh /app/service/artifacts /var/log /var/lib/docker /app/mattermost-docker /app/mastodon-docker 2>/dev/null'
  done;;
*) echo "usage: $0 start|stop N [FIRST] | status | disk"; exit 1;;
esac
