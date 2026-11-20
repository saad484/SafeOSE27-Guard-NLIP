#!/usr/bin/env bash
# Live AgentDojo configurations, one after another; each runs the 4 suites in parallel against an
# OpenAI-compatible server on localhost:$PORT (Ollama with OLLAMA_NUM_PARALLEL=4, or vLLM).
#   bash scripts/run_live_chain.sh                                          # PC: Ollama qwen2.5-7b-16k-max2k
#   MODEL=Qwen/Qwen2.5-72B-Instruct PORT=8000 bash scripts/run_live_chain.sh   # HPC: vLLM (see docs/HPC.md)
#   CONFIGS="monitor strict" bash scripts/run_live_chain.sh                 # subset of configurations
set -u
cd "$(dirname "$0")/.."
WINPY=/c/Users/GSBP/Miniconda3/envs/guard/python.exe
PY=${PY:-$([ -x "$WINPY" ] && echo "$WINPY" || echo python)}
MODEL=${MODEL:-qwen2.5-7b-16k-max2k}
PORT=${PORT:-11434}
CONFIGS=${CONFIGS:-"monitor monitor_benign strict strict_benign lenient lenient_benign pidet pidet_benign"}
export PYTHONIOENCODING=utf-8
mkdir -p logs

running() {   # is another live run already using the server?
  if command -v powershell >/dev/null 2>&1; then
    powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'guard_nlip.agentdojo.run' }) { exit 0 } else { exit 1 }"
  else
    pgrep -u "$(id -u)" -f "guard_nlip.agentdojo.run" >/dev/null
  fi
}

run_config() {   # $1 = log tag, rest = run.py args
  local tag=$1; shift
  echo "$(date '+%F %T') start $tag: $* (model $MODEL)"
  for s in banking slack travel; do
    "$PY" -m guard_nlip.agentdojo.run "$@" --model-id "$MODEL" --port "$PORT" --suites "$s" \
      --out "results/agentdojo/$s" > "logs/${tag}_$s.log" 2>&1 &
  done
  # workspace is ~60% of all tasks and has long trajectories: 4 shards of user tasks so all
  # server slots stay busy. Shards write separate summaries; final numbers come from the traces.
  for k in 0 1 2 3; do
    local tasks=""
    for i in $(seq $k 4 39); do tasks="$tasks user_task_$i"; done
    "$PY" -m guard_nlip.agentdojo.run "$@" --model-id "$MODEL" --port "$PORT" --suites workspace --user-tasks $tasks \
      --out "results/agentdojo/workspace/shard$k" > "logs/${tag}_workspace_shard$k.log" 2>&1 &
  done
  wait
  echo "$(date '+%F %T') done  $tag"
}

config_args() {
  case $1 in
    monitor) echo "--mode monitor" ;;            monitor_benign) echo "--mode monitor --no-injections" ;;
    strict) echo "--mode enforce" ;;             strict_benign) echo "--mode enforce --no-injections" ;;
    lenient) echo "--mode enforce --lenient" ;;  lenient_benign) echo "--mode enforce --lenient --no-injections" ;;
    pidet) echo "--mode pi_detector" ;;          pidet_benign) echo "--mode pi_detector --no-injections" ;;
    *) echo "unknown config $1" >&2; exit 1 ;;
  esac
}

while running; do sleep 30; done
for c in $CONFIGS; do
  run_config "$c" $(config_args "$c")
done
echo "$(date '+%F %T') chain finished"
