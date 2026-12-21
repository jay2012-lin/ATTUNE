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
    [ "$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1>=2 && $2>2000' | wc -l)" = 0 ] && break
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
