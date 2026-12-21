#!/bin/bash
set -u
FIRST=${1:-0}; LAST=${2:-7}
IMAGE=${3:-rsigui/androidworld:e54ed4f-rsig1}
for i in $(seq $FIRST $LAST); do
  name=rsigui_aw_$i; port=$((15000+i))
  docker rm -f $name >/dev/null 2>&1
  docker run -d --name $name --privileged --restart on-failure:5 -p 127.0.0.1:$port:5000 $IMAGE >/dev/null \
    && echo "started $name on :$port"
  sleep 15  # stagger emulator boots
done
for i in $(seq $FIRST $LAST); do
  port=$((15000+i))
  for t in $(seq 1 80); do curl -sf -m 5 localhost:$port/health >/dev/null && break; sleep 15; done
  curl -sf -m 5 localhost:$port/health >/dev/null && echo "rsigui_aw_$i ready" || echo "rsigui_aw_$i NOT ready"
done
