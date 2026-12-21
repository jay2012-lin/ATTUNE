#!/bin/bash
cd "${ATTUNE_ROOT:-.}"
R0=${1:-1}; R1=${2:-4}
LOG=envs/logs/v6_chain.log
say() { echo "[$(TZ=Asia/Singapore date '+%m-%d %H:%M')] $*" >> $LOG; }
export VERITAS_DIR=runs/veritas6
V=runs/veritas6
PY=envs/venv/train/bin/python
COLD=runs/baselines_rsi_4b/skillmaster/adapters/sft_review/policy
TCUT=${TCUT:-120}
LIBP=""
LIBP=${LIBP:-}
s27() {
  local TP=$(echo "$1" | tr ',' '\n' | wc -l)
  CUDA_VISIBLE_DEVICES=$1 VLLM_HOST=127.0.0.1 LD_LIBRARY_PATH=$LIBP$LD_LIBRARY_PATH setsid nohup \
    ${VLLM:-vllm} serve ${MODEL_DIR:-models}/Qwen3.8-27B \
    --served-model-name qwen3.8-27b-author --port $2 --host 127.0.0.1 --max-model-len 32768 \
    --tensor-parallel-size $TP --gpu-memory-utilization 0.9 --limit-mm-per-prompt '{"image": 4}' \
    --reasoning-parser qwen3 --max-num-seqs 64 > envs/logs/serve_27b_multi_$2.log 2>&1 < /dev/null 9>&- &
}
s4() { CUDA_VISIBLE_DEVICES=$1 PORT=$2 GPU_UTIL=${3:-0.85} setsid nohup bash scripts/serve_4b_joint.sh > envs/logs/serve_$2.log 2>&1 < /dev/null 9>&- & }
up() { for P in "$@"; do for i in $(seq 120); do curl -s -m 3 localhost:$P/v1/models > /dev/null && break; timeout 10 tail -f /dev/null; done; done; }
proxy() { setsid nohup $PY scripts/lora_proxy.py --port $1 --backends $2 > envs/logs/proxy_$1.log 2>&1 < /dev/null & timeout 8 tail -f /dev/null; }
killproxy() { for P in $(ps -u $(id -u) -o pid,args | grep "[l]ora_proxy.py --port $1" | awk '{print $1}'); do kill $P; done; }
load() { say "load $2 on :$1: $(curl -s -m 900 -X POST localhost:$1/v1/load_lora_adapter -H 'Content-Type: application/json' -d "{\"lora_name\":\"$2\",\"lora_path\":\"$PWD/$3\"}" | cut -c1-80)"; }
stop_vllm() {
  for P in $(ps -u $(id -u) -o pid,args | grep "[v]llm serve ${MODEL_DIR:-models}/Qwen3" | awk '{print $1}'); do kill $P; done
  for P in $(ps -u $(id -u) -o pid,args | grep "[l]ora_proxy.py" | awk '{print $1}'); do kill $P; done
  for i in $(seq 90); do
    [ "$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1!=1 && $2>2000' | wc -l)" = 0 ] && break
    timeout 5 tail -f /dev/null
  done
  timeout 20 tail -f /dev/null
}
hf7() {  # run "v6.py $1 --r R --shard k --nshard 7" on the 7 GPUs, wait
  local pids="" k=0 G
  mkdir -p envs/logs/v6_hf
  for G in 0 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$G PYTHONPATH=$PWD $PY scripts/v6.py $1 --r $2 --shard $k --nshard 7 > envs/logs/v6_hf/$1_r$2_$k.log 2>&1 &
    pids="$pids $!"; k=$((k+1))
  done
  wait $pids          # HF scoring jobs
}
export RSIGUI_ACTOR=qwen3.5-4b PRISM_BASELINE_SAMPLER=1 PRISM_NO_JUDGE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PRISM8_DEV=splits/prism8_dev300.json
ev() {  # IID: outdir model domain envs port library
  local s O t
  for s in val dev; do
    O=$1/$s/$3; mkdir -p $O
    for t in 1 2 3; do
      $PY scripts/prism8_eval.py --artifact $6 --model $2 --domain $3 --split $s --envs $4 --base-port $5 \
        --executor-url http://localhost:8020/v1 --out $O >> $O/eval.log 2>&1
      grep -q "episodes, 0 to run" $O/eval.log && break
    done
  done
}
evo() {  # OOD-val: outdir model domain envs port library
  local O=$1/ood/$3 t
  mkdir -p $O
  for t in 1 2 3; do
    PRISM8_DEV=splits/v6_oodval.json $PY scripts/prism8_eval.py --artifact $6 --model $2 --domain $3 --split dev \
      --envs $4 --base-port $5 --executor-url http://localhost:8020/v1 --out $O >> $O/eval.log 2>&1
    grep -q "episodes, 0 to run" $O/eval.log && break
  done
}
summ() {  # IID (held-out apps excluded) and OOD-val per arm
  $PY - "$@" >> $LOG 2>&1 <<'EOF'
import json, sys
HOLD = lambda d, t: (d == 'androidworld' and str(t).startswith(('Expense', 'SimpleSms', 'Notes'))) or (d == 'osworld' and 'thunderbird' in str(t))
def rows(f, d, drop):
    out = []
    try:
        for l in open(f):
            if '"reward"' not in l:
                continue
            x = json.loads(l)
            if drop and HOLD(d, x.get('template') or x.get('task') or ''):
                continue
            out.append(float(x.get('reward') or 0))
    except FileNotFoundError:
        pass
    return out
for root in sys.argv[1:]:
    arm = root.split('/')[-1]
    for sp in ('val', 'dev', None):
        tot = n = 0; parts = []
        for d in ('androidworld', 'osworld', 'vwa_shopping', 'crafter', 'babaisai'):
            r = []
            for s in ((sp,) if sp else ('val', 'dev')):
                r += rows(f'{root}/{s}/{d}/results.jsonl', d, True)
            if r:
                parts.append(f'{d[:5]} {100 * sum(r) / len(r):.1f}'); tot += sum(r); n += len(r)
        print(f"V6CURVE {arm:6s} IID {sp or 'both':4s} ALL {100 * tot / max(n, 1):.2f} (n={n}) | " + ' '.join(parts))
    tot = n = 0; parts = []; macro = []
    for d in ('androidworld', 'osworld', 'webarena_reddit', 'webarena_shopping_admin', 'minihack'):
        r = rows(f'{root}/ood/{d}/results.jsonl', d, False)
        if r:
            parts.append(f'{d[:9]} {100 * sum(r) / len(r):.1f}'); tot += sum(r); n += len(r); macro.append(100 * sum(r) / len(r))
    print(f"V6CURVE {arm:6s} OOD      ALL {100 * tot / max(n, 1):.2f} macro {sum(macro) / max(len(macro), 1):.2f} (n={n}) | " + ' '.join(parts))
EOF
}

$PY scripts/v6.py init >> envs/logs/v6.log 2>&1
for R in $(seq $R0 $R1); do
  PREV=$((R-1))
  [ -f $V/adapters/s$R/DONE ] && [ -f $V/eval/s$R/done ] && { say "round $R already done"; continue; }
  say "V6 round $R start; ledger: $($PY scripts/v6.py ledger 2>/dev/null | tail -1)"
  M=$V/adapters/s$PREV/policy; [ $PREV = 0 ] && M=$COLD
  if [ ! -f $V/TEACHER_DONE_r$R ]; then
    stop_vllm
    $PY scripts/v6.py tasks --r $R >> envs/logs/v6.log 2>&1
    [ -f $V/tasks_r$R.json ] || { say "V6 FAILED: tasks r$R"; exit 1; }
    grep -E "replay|fresh" envs/logs/v6.log | tail -5 | sed 's/^/  /' >> $LOG
    s4 0 8030; s4 3 8031
    for x in "4,5 8042" "6,7 8043" "2 8044"; do set -- $x; s27 $1 $2; done
    up 8030 8031
    proxy 8020 8030,8031
    load 8020 v6-s$PREV $M
    up 8042 8043 8044
    proxy 8040 8042,8043,8044
    $PY scripts/v6.py student --r $R --url http://localhost:8020/v1 >> envs/logs/v6_student_r$R.log 2>&1 &
    TS=$!
    $PY scripts/v6.py teacher --r $R --url http://localhost:8040/v1 >> envs/logs/v6_teacher_r$R.log 2>&1 &
    TT=$!
    wait $TS          # student job
    [ -f $V/STUDENT_DONE_r$R ] || { say "V6 FAILED: student r$R"; kill $TT; exit 1; }
    say "round $R student done; ledger: $($PY scripts/v6.py ledger 2>/dev/null | tail -1)"
    for P in $(ps -u $(id -u) -o pid,args | grep "[v]llm serve ${MODEL_DIR:-models}/Qwen3.5-4B" | awk '{print $1}'); do kill $P; done
    killproxy 8020
    timeout 30 tail -f /dev/null
    s27 0,3 8041; up 8041
    killproxy 8040; proxy 8040 8041,8042,8043,8044
    T0=$(date +%s)
    while kill -0 $TT 2>/dev/null && [ $(( $(date +%s) - T0 )) -lt $((TCUT*60)) ]; do timeout 60 tail -f /dev/null; done
    if kill -0 $TT 2>/dev/null; then kill $TT; say "teacher r$R cut after ${TCUT} min past the student"; fi
    wait $TT          # teacher job
    touch $V/TEACHER_DONE_r$R
  else
    stop_vllm
    s27 0,3 8041; for x in "4,5 8042" "6,7 8043" "2 8044"; do set -- $x; s27 $1 $2; done
    up 8041 8042 8043 8044; proxy 8040 8041,8042,8043,8044
  fi
  say "round $R rollouts done; ledger: $($PY scripts/v6.py ledger 2>/dev/null | tail -1)"
  SRC=""; for k in $(seq 1 $R); do SRC="$SRC,v:vs$k,v:vt$k"; done; SRC=${SRC#,}
  if [ ! -f $V/lib$R/meta.json ]; then
    $PY scripts/veritas_lib.py --url http://localhost:8040/v1 --out $V/lib$R --src $SRC >> envs/logs/v6_lib$R.log 2>&1
  fi
  [ -f $V/lib$R/meta.json ] || { say "V6 FAILED: lib$R (see envs/logs/v6_lib$R.log)"; exit 1; }
  if [ ! -f $V/lib${R}f/meta.json ]; then
    NAV_FAMS=gui-mobile $PY scripts/veritas_nav.py --url http://localhost:8040/v1 --base $V/lib$R --out $V/lib${R}g --src $SRC >> envs/logs/v6_lib$R.log 2>&1
    B=$V/lib${R}g; grep -q VERITAS_NAV_DONE envs/logs/v6_lib$R.log || { B=$V/lib$R; say "nav lib$R failed; game cards on lib$R"; }
    $PY scripts/veritas_struct.py --base $B --out $V/lib${R}f --src $SRC --url http://localhost:8040/v1 >> envs/logs/v6_lib$R.log 2>&1
    [ -f $V/lib${R}f/meta.json ] || { cp -r $B $V/lib${R}f; say "struct lib$R failed; lib${R}f = $B"; }
    $PY scripts/v6.py postlib --lib $V/lib${R}f >> envs/logs/v6.log 2>&1
  fi
  say "lib${R}f: $(python3 -c "
import json
for f in ('gui-mobile','gui-desktop','gui-web','game-crafter','game-baba'):
    try:
        b=json.load(open('$V/lib${R}f/%s.json'%f)); print(f[:8], len(b['general_skills']), sum(len(v) for v in b['task_specific_skills'].values()), len(b['common_mistakes']), end='; ')
    except Exception: print(f[:8], 'none', end='; ')")"
  [ -f $V/claims/r$R.json ] || $PY scripts/v6.py claims --r $R --url http://localhost:8040/v1 >> envs/logs/v6.log 2>&1
  [ -f $V/para/r$R.json ] || $PY scripts/v6.py para --r $R --url http://localhost:8040/v1 >> envs/logs/v6.log 2>&1
  grep "V5_CLAIMS r$R\|V6_PARA r$R" envs/logs/v6.log | tail -2 >> $LOG
  stop_vllm
  if [ ! -f $V/scores/r$R.json ]; then
    hf7 score $R
    $PY scripts/v6.py merge --r $R --nshard 7 >> envs/logs/v6.log 2>&1
  fi
  grep -q "VERITAS_SCORED $R" envs/logs/v6.log || { say "V6 FAILED: score r$R"; exit 1; }
  if [ ! -f $V/cf_r$R/scores/r1cf.json ]; then
    hf7 cfscore $R
    $PY scripts/v6.py cfmerge --r $R --nshard 7 >> envs/logs/v6.log 2>&1
  fi
  grep -q "V6_CF_MERGED $R" envs/logs/v6.log || { say "V6 FAILED: cf score r$R"; exit 1; }
  grep "^CF " envs/logs/v6.log | tail -2 | sed "s/^/  r$R /" >> $LOG
  $PY scripts/v6.py build --r $R >> envs/logs/v6.log 2>&1
  grep "V6_TRUST r$R\|V6_LAMBDA r$R\|V6_REQ r$R" envs/logs/v6.log | tail -3 >> $LOG
  [ -f $V/train/s${R}a.json ] || { say "V6 FAILED: build r$R"; exit 1; }
  pids=""
  for A in s${R}a s${R}b s${R}c; do
    [ -f $V/adapters/$A/DONE ] && continue
    $PY scripts/kto_worker.py launch --request $V/train/$A.json --gpus 0,2,3,4,5,6,7 >> envs/logs/v6_train.log 2>&1 &
    pids="$pids $!"
  done
  wait $pids          # training jobs
  for A in s${R}a s${R}b s${R}c; do [ -f $V/adapters/$A/DONE ] || { say "V6 FAILED: train $A"; exit 1; }; done
  $PY scripts/veritas_soup.py --root $V/adapters --out $V/adapters/s$R --rank 64 s${R}a s${R}b s${R}c >> envs/logs/v6.log 2>&1
  [ -f $V/adapters/s$R/DONE ] || { say "V6 FAILED: soup s$R"; exit 1; }
  say "s$R = soup(s${R}a s${R}b s${R}c) trained (init $([ $R = 1 ] && echo cold || echo s$PREV))"
  stop_vllm
  bash scripts/web_env.sh reddit > envs/logs/v6_webenv.log 2>&1; bash scripts/web_env.sh shopping_admin >> envs/logs/v6_webenv.log 2>&1
  PORT=8030; BACK=""
  for G in 0 2 3 4 5 6 7; do s4 $G $PORT; BACK="$BACK,$PORT"; PORT=$((PORT+1)); done
  [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 1)" -lt 5 ] && { s4 1 8039 0.45; BACK="$BACK,8039"; }
  BACK=${BACK#,}
  up ${BACK//,/ }
  proxy 8020 $BACK
  load 8020 v6-s$R $V/adapters/s$R/policy
  ARMS="s$R"
  if [ $R = 1 ]; then load 8020 v6-s0 $COLD; ARMS="s0 s1"; fi
  say "V6 r$R eval start ($ARMS)"
  pids=""; i=0
  for A in $ARMS; do
    L=$V/lib${A#s}f
    [ -f $V/eval/$A/done ] && { i=$((i+1)); continue; }
    ev $V/eval/$A v6-$A androidworld 7 $((15000 + 7*i)) $L & pids="$pids $!"
    ev $V/eval/$A v6-$A osworld 7 $((18000 + 7*i)) $L & pids="$pids $!"
    ev $V/eval/$A v6-$A vwa_shopping 6 $((6*i)) $L & pids="$pids $!"
    ev $V/eval/$A v6-$A crafter 10 $((16000 + 10*i)) $L & pids="$pids $!"
    ev $V/eval/$A v6-$A babaisai 10 $((16050 + 10*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A androidworld 4 $((15014 + 4*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A osworld 3 $((18014 + 3*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A webarena_reddit 2 $((2*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A webarena_shopping_admin 2 $((2*i)) $L & pids="$pids $!"
    evo $V/eval/$A v6-$A minihack 4 $((16100 + 4*i)) $L & pids="$pids $!"
    i=$((i+1))
  done
  wait $pids          # eval jobs
  for A in $ARMS; do touch $V/eval/$A/done; summ $V/eval/$A; done
  stop_vllm
  say "V6_ROUND_DONE $R"
done
say "V6_CHAIN_DONE $R0-$R1"
