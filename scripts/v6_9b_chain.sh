#!/bin/bash
source scripts/v6_funcs.sh
cd "${ATTUNE_ROOT:-.}"
export VERITAS_DIR=runs/veritas6_9b V6_ACTOR=9b RSIGUI_ACTOR=qwen3.5-9b
V=runs/veritas6_9b; LOG=envs/logs/v6_9b.log; TCUT=120
COLD=runs/baselines_rsi/skillmaster/adapters/sft_review/policy
R0=${1:-1}; R1=${2:-4}
s9() { CUDA_VISIBLE_DEVICES=$1 PORT=$2 GPU_UTIL=${3:-0.85} setsid nohup bash scripts/serve_9b_joint.sh > envs/logs/serve_$2.log 2>&1 < /dev/null 9>&- & }
hf6() { local pids="" k=0 G; mkdir -p envs/logs/v6_hf
  for G in 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$PWD $PY scripts/v6.py $1 --r $2 --shard $k --nshard 6 > envs/logs/v6_hf/9b_$1_r$2_$k.log 2>&1 &
    pids="$pids $!"; k=$((k+1)); done
  wait $pids          # HF scoring jobs
}
PYL=envs/logs/v6_9b_py.log
$PY scripts/v6.py init >> $PYL 2>&1
for R in $(seq $R0 $R1); do
  PREV=$((R-1))
  [ -f $V/adapters/s$R/DONE ] && [ -f $V/eval/s$R/done ] && { say "9B round $R already done"; continue; }
  say "V6 9B round $R start; ledger: $($PY scripts/v6.py ledger 2>/dev/null | tail -1)"
  M=$V/adapters/s$PREV/policy; [ $PREV = 0 ] && M=$COLD
  if [ ! -f $V/TEACHER_DONE_r$R ]; then
    stop_vllm
    [ -f $V/tasks_r$R.json ] || $PY scripts/v6.py tasks --r $R >> $PYL 2>&1
    [ -f $V/tasks_r$R.json ] || { say "V6 9B FAILED: tasks r$R"; exit 1; }
    grep -E "tasks \(" $PYL | tail -5 | sed 's/^/  /' >> $LOG
    s9 2 8030; s9 3 8031; s27 4,5 8042; s27 6,7 8043
    up 8030 8031; proxy 8020 8030,8031; load 8020 v6-s$PREV $M
    grep -q "load v6-s$PREV on :8020: Success" <(tail -1 $LOG) || { say "V6 9B FAILED: load s$PREV"; exit 1; }
    up 8042 8043; proxy 8040 8042,8043
    $PY scripts/v6.py student --r $R --url http://localhost:8020/v1 >> envs/logs/v6_9b_student_r$R.log 2>&1 & TS=$!
    $PY scripts/v6.py teacher --r $R --url http://localhost:8040/v1 >> envs/logs/v6_9b_teacher_r$R.log 2>&1 & TT=$!
    wait $TS          # student job
    [ -f $V/STUDENT_DONE_r$R ] || { say "V6 9B FAILED: student r$R"; kill $TT; exit 1; }
    say "9B round $R student done; ledger: $($PY scripts/v6.py ledger 2>/dev/null | tail -1)"
    for P in $(ps -u $(id -u) -o pid,args | grep "[v]llm serve ${MODEL_DIR:-models}/Qwen3.5-9B" | awk '{print $1}'); do kill $P; done
    killproxy 8020; timeout 30 tail -f /dev/null
    s27 2,3 8041; up 8041
    killproxy 8040; proxy 8040 8041,8042,8043
    T0=$(date +%s)
    while kill -0 $TT 2>/dev/null && [ $(( $(date +%s) - T0 )) -lt $((TCUT*60)) ]; do timeout 60 tail -f /dev/null; done
    if kill -0 $TT 2>/dev/null; then kill $TT; say "9B teacher r$R cut after ${TCUT} min past the student"; fi
    wait $TT          # teacher job
    touch $V/TEACHER_DONE_r$R
  else
    stop_vllm
    s27 2,3 8041; s27 4,5 8042; s27 6,7 8043; up 8041 8042 8043; proxy 8040 8041,8042,8043
  fi
  say "9B round $R rollouts done; ledger: $($PY scripts/v6.py ledger 2>/dev/null | tail -1)"
  SRC=""; for k in $(seq 1 $R); do SRC="$SRC,v:vs$k,v:vt$k"; done; SRC=${SRC#,}
  LL=envs/logs/v6_9b_lib$R.log
  [ -f $V/lib$R/meta.json ] || $PY scripts/veritas_lib.py --url http://localhost:8040/v1 --out $V/lib$R --src $SRC >> $LL 2>&1
  [ -f $V/lib$R/meta.json ] || { say "V6 9B FAILED: lib$R"; exit 1; }
  if [ ! -f $V/lib${R}f/meta.json ]; then
    NAV_FAMS=gui-mobile $PY scripts/veritas_nav.py --url http://localhost:8040/v1 --base $V/lib$R --out $V/lib${R}g --src $SRC >> $LL 2>&1
    B=$V/lib${R}g; grep -q VERITAS_NAV_DONE $LL || { B=$V/lib$R; say "9B nav lib$R failed; game cards on lib$R"; }
    $PY scripts/veritas_struct.py --base $B --out $V/lib${R}f --src $SRC --url http://localhost:8040/v1 >> $LL 2>&1
    [ -f $V/lib${R}f/meta.json ] || { cp -r $B $V/lib${R}f; say "9B struct lib$R failed; lib${R}f = $B"; }
    $PY scripts/v6.py postlib --lib $V/lib${R}f >> $PYL 2>&1
  fi
  [ -f $V/claims/r$R.json ] || $PY scripts/v6.py claims --r $R --url http://localhost:8040/v1 >> $PYL 2>&1
  [ -f $V/para/r$R.json ] || $PY scripts/v6.py para --r $R --url http://localhost:8040/v1 >> $PYL 2>&1
  grep "V5_CLAIMS r$R\|V6_PARA r$R" $PYL | tail -2 >> $LOG
  stop_vllm
  if [ ! -f $V/scores/r$R.json ]; then hf6 score $R; $PY scripts/v6.py merge --r $R --nshard 6 >> $PYL 2>&1; fi
  grep -q "VERITAS_SCORED $R" $PYL || { say "V6 9B FAILED: score r$R"; exit 1; }
  if [ ! -f $V/cf_r$R/scores/r1cf.json ]; then hf6 cfscore $R; $PY scripts/v6.py cfmerge --r $R --nshard 6 >> $PYL 2>&1; fi
  grep -q "V6_CF_MERGED $R" $PYL || { say "V6 9B FAILED: cf score r$R"; exit 1; }
  $PY scripts/v6.py build --r $R >> $PYL 2>&1
  grep "V6_LAMBDA r$R\|V6_REQ r$R" $PYL | tail -2 >> $LOG
  [ -f $V/train/s${R}a.json ] || { say "V6 9B FAILED: build r$R"; exit 1; }
  pids=""
  for x in "s${R}a 2,3" "s${R}b 4,5" "s${R}c 6,7"; do set -- $x
    [ -f $V/adapters/$1/DONE ] && continue
    $PY scripts/kto_worker.py launch --request $V/train/$1.json --gpus $2 >> envs/logs/v6_9b_train.log 2>&1 & pids="$pids $!"
  done
  wait $pids          # training jobs
  for A in s${R}a s${R}b s${R}c; do [ -f $V/adapters/$A/DONE ] || { say "V6 9B FAILED: train $A"; exit 1; }; done
  $PY scripts/veritas_soup.py --root $V/adapters --out $V/adapters/s$R --rank 64 s${R}a s${R}b s${R}c >> $PYL 2>&1
  [ -f $V/adapters/s$R/DONE ] || { say "V6 9B FAILED: soup s$R"; exit 1; }
  say "9B s$R = soup(s${R}a s${R}b s${R}c) trained"
  stop_vllm
  bash scripts/web_env.sh reddit > envs/logs/v6_webenv.log 2>&1; bash scripts/web_env.sh shopping_admin >> envs/logs/v6_webenv.log 2>&1
  BACK=""; P=8031
  for G in 2 3 4 5 6 7; do s9 $G $P; BACK="$BACK,$P"; P=$((P+1)); done
  BACK=${BACK#,}; up ${BACK//,/ }; proxy 8020 $BACK
  load 8020 v6-s$R $V/adapters/s$R/policy
  ARMS="s$R"; [ $R = 1 ] && { load 8020 v6-s0 $COLD; ARMS="s0 s1"; }
  say "V6 9B r$R eval start ($ARMS)"
  pids=""; i=0
  for A in $ARMS; do
    L=$V/lib${A#s}f
    [ -f $V/eval/$A/done ] && { i=$((i+1)); continue; }
    if [ "$ARMS" = "s$R" ]; then E=2; else E=1; fi
    ev $V/eval/$A v6-$A androidworld $((7*E)) $((15000 + 7*i)) $L & pids="$pids $!"
    ev $V/eval/$A v6-$A osworld $((7*E)) $((18000 + 7*i)) $L & pids="$pids $!"
    ev $V/eval/$A v6-$A vwa_shopping $((6*E)) $((6*i)) $L & pids="$pids $!"
    ev $V/eval/$A v6-$A crafter $((10*E)) $((16000 + 10*i)) $L & pids="$pids $!"
    ev $V/eval/$A v6-$A babaisai $((10*E)) $((16050 + 10*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A androidworld $((4*E)) $((15014 + 4*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A osworld $((3*E)) $((18014 + 3*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A webarena_reddit $((2*E)) $((2*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A webarena_shopping_admin $((2*E)) $((2*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A minihack $((4*E)) $((16100 + 4*i)) $L & pids="$pids $!"
    i=$((i+1))
  done
  wait $pids          # eval jobs
  for A in $ARMS; do touch $V/eval/$A/done; summ $V/eval/$A; done
done
say "V6_9B_CHAIN_DONE"
