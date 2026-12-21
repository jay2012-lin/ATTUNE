#!/bin/bash
IMAGE=rsigui/androidworld:e54ed4f-rsig1
for i in "$@"; do
  name=rsigui_aw_$i; p=$((15000+i))
  docker rm -f $name >/dev/null 2>&1
  docker run -d --name $name --privileged --restart on-failure:5 -p 127.0.0.1:$p:5000 $IMAGE >/dev/null && echo "[$(date +%H:%M)] recreated $name"
  sleep 15
done
for i in "$@"; do
  p=$((15000+i)); ok=0
  for t in $(seq 1 80); do
    [ "$(curl -s -m 20 -o /dev/null -w '%{http_code}' localhost:$p/screenshot_png)" = 200 ] && { ok=1; break; }; sleep 15
  done
  echo "[$(date +%H:%M)] aw_$i screenshot $([ $ok = 1 ] && echo OK || echo FAILED)"
done
echo RECREATE_DONE
