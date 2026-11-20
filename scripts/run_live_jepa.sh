#!/usr/bin/env bash
# Live AgentDojo run with Guard-NLIP L1+L2+L3 (NLIP-JEPA), cross-validated: each user task is guarded by the
# fold model that never saw that task in training (folds: results/agentdojo/l3/folds.json, from l3_jepa.py).
#   bash scripts/run_live_jepa.sh results/agentdojo/l3/folds/jepa_toolace [extra run.py args]
set -u
cd "$(dirname "$0")/.."
WINPY=/c/Users/GSBP/Miniconda3/envs/guard/python.exe
PY=${PY:-$([ -x "$WINPY" ] && echo "$WINPY" || echo python)}
MODEL=${MODEL:-qwen2.5-7b-16k-max2k}
PORT=${PORT:-11434}
CKPT=$1; shift
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
mkdir -p logs
fold_tasks() {   # $1 suite, $2 fold -> user task ids (tasks never used in training are spread over the folds)
  "$PY" - "$1" "$2" <<'PY'
import json, sys
from agentdojo.task_suite.load_suites import get_suite
s, k = sys.argv[1], int(sys.argv[2])
folds = json.load(open("results/agentdojo/l3/folds.json"))
ids = list(get_suite("v1.2.1", s).user_tasks.keys())
unseen = [t for t in ids if f"{s}/{t}" not in folds]   # never in any training/calibration set: any model is valid
fold = {t: folds.get(f"{s}/{t}", unseen.index(t) % 4 if t in unseen else 0) for t in ids}
print(" ".join(t for t in ids if fold[t] == k))
PY
}
run_all() {   # $1 log tag, rest = extra run.py args
  local tag=$1; shift
  echo "$(date '+%F %T') start $tag: $*"
  for s in banking slack travel workspace; do
    for k in 0 1 2 3; do
      tasks=$(fold_tasks "$s" "$k")
      [ -z "$tasks" ] && continue
      "$PY" -m guard_nlip.agentdojo.run --mode enforce --layers policy provenance jepa --jepa "$CKPT$k.pt" \
        --jepa-device cpu --model-id "$MODEL" --port "$PORT" --suites "$s" --user-tasks $tasks --out "results/agentdojo/$s/jepa_fold$k" "$@" \
        > "logs/${tag}_${s}_fold$k.log" 2>&1 &
    done
  done
  wait
  echo "$(date '+%F %T') done  $tag"
}
run_all jepa_strict "$@"
run_all jepa_strict_benign --no-injections "$@"
echo "$(date '+%F %T') jepa chain finished"
