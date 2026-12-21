#!/bin/bash
set -u
declare -A PORT=([shopping]=17770 [shopping_admin]=17780 [reddit]=19999)

PRELUDE='grep -rl "listen \[::\]" /etc/nginx/ 2>/dev/null | xargs -r sed -i "/listen \[::\]/d"
y=/usr/share/java/elasticsearch/config/elasticsearch.yml
[ -f $y ] && ! grep -q threshold_enabled $y && echo "cluster.routing.allocation.disk.threshold_enabled: false" >> $y
if [ -d /var/lib/mysql-ram ]; then cp -a /var/lib/mysql/. /var/lib/mysql-ram/ && printf "[mysqld]\ndatadir=/var/lib/mysql-ram\n" > /etc/my.cnf.d/zz-ram.cnf; fi
exec "$@"'

start_one() {   # site name port   (env DB_RAM=1: MySQL datadir on tmpfs)
  local s=$1 name=$2 p=$3 t0=$SECONDS c=000 img=${WA_IMAGE_PREFIX:-rsigui/webarena-verified}-$1:${WA_IMAGE_TAG:-0.1.0-sec2} ram=()
  [ "${DB_RAM:-0}" = 1 ] && ram=(--tmpfs /var/lib/mysql-ram:rw,size=6g)
  local entry=$(docker inspect $img --format '{{index .Config.Entrypoint 0}}')
  docker rm -f $name >/dev/null 2>&1
  docker run -d --name $name --label rsigui.web=$s -p 127.0.0.1:$p:80 -p 127.0.0.1:$((p+1)):8877 "${ram[@]}" \
    -e WA_ENV_CTRL_EXTERNAL_SITE_URL=http://localhost:$p --entrypoint /bin/sh $img -c "$PRELUDE" sh \
    $entry supervisord -n -j /supervisord.pid >/dev/null || return 1
  for i in $(seq 1 120); do docker exec $name test -S /run/supervisord.sock 2>/dev/null && break; sleep 1; done
  if docker exec $name test -f /etc/supervisor.d/elasticsearch.ini; then
    for i in $(seq 1 120); do docker exec $name curl -sf localhost:9200/_cluster/health >/dev/null && break; sleep 1; done
  fi
  for i in $(seq 1 120); do docker exec $name supervisorctl status env-ctrl-init 2>/dev/null | grep -q EXITED && break; sleep 1; done
  docker exec $name grep -q Error /tmp/env-ctrl-init.log 2>/dev/null && docker exec $name env-ctrl init --base-url "http://localhost:$p" >/dev/null 2>&1
  for i in $(seq 1 60); do c=$(curl -s -o /dev/null -w "%{http_code}" -m 20 localhost:$p/); [ "$c" = 200 ] && break; sleep 2; done
  echo "$s $name: http://localhost:$p -> $c ($((SECONDS-t0))s)"
  [ "$c" = 200 ]
}

case ${1:-all} in
  one) start_one $2 $3 $4 ;;          # e.g. DB_RAM=1 scripts/web_env.sh one shopping rsigui_webpool_shopping_0 17800
  pool)
    n=$2; first=${3:-0}
    for i in $(seq $first $((first+n-1))); do DB_RAM=1 start_one shopping rsigui_webpool_shopping_$i $((17800+2*i)) & sleep 3; done
    wait ;;
  down-pool)
    n=$2; first=${3:-0}
    for i in $(seq $first $((first+n-1))); do docker rm -f rsigui_webpool_shopping_$i >/dev/null 2>&1; done ;;
  *)
    sites=${1:-all}; [ "$sites" = all ] && sites="shopping shopping_admin reddit"
    for s in $sites; do start_one $s rsigui_web_$s ${PORT[$s]}; done ;;
esac
