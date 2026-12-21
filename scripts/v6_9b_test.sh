#!/bin/bash
source scripts/v6_funcs.sh
export VERITAS_DIR=runs/veritas6_9b V6_ACTOR=9b RSIGUI_ACTOR=qwen3.5-9b
V=runs/veritas6_9b; LOG=envs/logs/v6_9b.log
s9() { CUDA_VISIBLE_DEVICES=$1 PORT=$2 GPU_UTIL=${3:-0.85} setsid nohup bash scripts/serve_9b_joint.sh > envs/logs/serve_$2.log 2>&1 < /dev/null 9>&- & }
cd "${ATTUNE_ROOT:-.}"
unset PRISM8_DEV
SEL=${SEL:-4}
TAG=s${SEL}_lib${SEL}f; LORA=$V/adapters/s${SEL}/policy; LIB=$V/lib${SEL}f; M=v6-test-9b-s${SEL}
T=$V/test/$TAG; mkdir -p $T
echo "{\"tag\": \"$TAG\", \"adapter\": \"$LORA\", \"library\": \"$LIB\", \"rule\": \"round selected by the validation gate\"}" > $V/final.json
BACK=""; P=8031
for G in 2 3 4 5 6 7; do curl -s -m 3 localhost:$P/v1/models > /dev/null || s9 $G $P; BACK="$BACK,$P"; P=$((P+1)); done
BACK=${BACK#,}
up ${BACK//,/ }
curl -s -m 3 localhost:8020/v1/models > /dev/null || proxy 8020 $BACK
load 8020 $M $LORA
grep -q "load $M on :8020: Success" <(tail -3 $LOG) || { say "V6 9B TEST FAILED: load"; exit 1; }
want() { case $1/$2 in
  androidworld/iid_unseen_template|androidworld/iid_new_instance) echo 64;; androidworld/ood_test_unseen_app) echo 218;;
  osworld/iid_eval) echo 128;; osworld/ood_unseen_app) echo 65;; osworld/ood_multi_apps) echo 75;;
  vwa_shopping/iid_eval|crafter/iid_eval|minihack/ood_test) echo 128;; babaisai/iid_eval) echo 120;;
  mobileworld/ood_gui_only) echo 115;; *) echo 64;; esac; }
rows() { local n; n=$(grep -c '"reward"' $1/results.jsonl 2>/dev/null); echo ${n:-0}; }
heal_mw() {
  local i n
  for i in $(seq $(( $1 - 26800 )) $(( $1 - 26800 + $2 - 1 ))); do
    curl -s -m 20 http://localhost:$((26800+i))/health | grep -q '"ok":true' && continue
    say "test: restarting rsigui_mw_$i"; docker restart rsigui_mw_$i > /dev/null
  done
  for i in $(seq $(( $1 - 26800 )) $(( $1 - 26800 + $2 - 1 ))); do n=0
    until curl -s -m 20 http://localhost:$((26800+i))/health | grep -q '"ok":true' || [ $n -ge 60 ]; do timeout 20 tail -f /dev/null; n=$((n+1)); done
  done
}
tev() {
  local d=$1 s=$2 O=$T/$1/$2 t
  mkdir -p $O
  for t in $(seq 1 ${5:-3}); do
    [ $(rows $O) -ge $(want $d $s) ] && break
    [ $d = mobileworld ] && heal_mw $4 $3
    $PY scripts/prism8_eval.py --artifact $LIB --model $M --domain $d --split $s --envs $3 --base-port $4 \
      --executor-url http://localhost:8020/v1 --out $O >> $O/eval.log 2>&1
    [ $(rows $O) -ge $(want $d $s) ] || { say "test $d/$s: $(rows $O)/$(want $d $s) after run $t"; timeout 60 tail -f /dev/null; }
  done
  say "test done $d/$s ($(rows $O)/$(want $d $s))"
}
bash scripts/web_env.sh reddit > envs/logs/v6_webenv.log 2>&1; bash scripts/web_env.sh shopping_admin >> envs/logs/v6_webenv.log 2>&1
say "V6 9B TEST $TAG start (13 splits, GPUs 2-7)"
pids=""
( tev androidworld iid_unseen_template 16 15000; tev androidworld iid_new_instance 16 15000
  tev androidworld ood_test_unseen_app 16 15000
  for i in $(seq 0 23); do docker stop rsigui_aw_$i > /dev/null 2>&1; done
  say "test: AW done; AW 0-23 stopped (emulator cap); starting MobileWorld"
  for i in $(seq 1 8); do docker start rsigui_mw_$i > /dev/null 2>&1; timeout 20 tail -f /dev/null; done
  timeout 1800 bash scripts/mobileworld_pool.sh start 8 1 >> envs/logs/v6_test_pools.log 2>&1
  tev mobileworld ood_gui_only 8 26801 8
  bash scripts/mobileworld_pool.sh stop 8 1 > /dev/null 2>&1
  for i in $(seq 0 23); do docker start rsigui_aw_$i > /dev/null 2>&1; done ) & pids="$pids $!"
( tev osworld iid_eval 14 18000; tev osworld ood_unseen_app 14 18000; tev osworld ood_multi_apps 14 18000 ) & pids="$pids $!"
( tev vwa_shopping iid_eval 12 0 ) & pids="$pids $!"
( tev crafter iid_eval 32 16000 ) & pids="$pids $!"
( tev babaisai iid_eval 24 16050 ) & pids="$pids $!"
( tev minihack ood_test 8 16100 ) & pids="$pids $!"
( tev webarena_reddit ood_reddit 4 0; tev webarena_shopping_admin ood_shopping_admin 4 0 ) & pids="$pids $!"
wait $pids          # test eval groups
VERITAS_ROOT=$T $PY scripts/veritas_test_table.py > $T/table.txt 2>&1
V9=1 $PY - >> $T/table.txt 2>&1 <<'PYEOF'
import sys; sys.path.insert(0,'scripts')
import prism8_test_table as P
P.ROWS=[('VERITAS 9B (s4_lib4f)','runs/veritas6_9b/test/s4_lib4f'),('VERITAS 4B (s4_lib4f)','runs/veritas6/test/s4_lib4f')]+[(m+' 9B',f'runs/eval_rsi/{m}') for m in ('skillmaster','reasoningbank','skillrl','ui_voyager','agent0','mm_opsd','evolver','evoskill_gui','ace')]+[('raw 9B','runs/baselines/qwen3.5-9b'),('raw 27B (reference)','runs/baselines/qwen3.8-27b')]
print()
P.main()
PYEOF
say "V6_9B_TEST_DONE $TAG"
