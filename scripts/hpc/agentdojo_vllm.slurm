#!/bin/bash
# Guard-NLIP AgentDojo experiments with a strong open model served by vLLM on the same GPU node.
# Default model: Qwen/Qwen3.8-27B (bf16, ~56 GB of weights -> one 80 GB GPU). See docs/HPC.md.
# Fill in the CHANGE_ME lines and the environment section before submitting:
#   JOB=judge sbatch scripts/hpc/agentdojo_vllm.slurm   # L3 judge comparison on the recorded calls (minutes)
#   JOB=agent sbatch scripts/hpc/agentdojo_vllm.slurm   # full live AgentDojo chain, model = the agent (hours)
#SBATCH --job-name=guard-nlip
#SBATCH --partition=CHANGE_ME          # GPU partition
#SBATCH --account=CHANGE_ME            # remove if your cluster has no accounts
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                   # 1 x 80 GB for Qwen3.8-27B bf16 (2 x 40 GB: --gres=gpu:2 and TP=2)
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs

# ---- environment (adapt to the cluster)
# module load cuda/12.x
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate guard
PY=${PY:-python}                        # python of the "guard" env (experiments)
VLLM_BIN=${VLLM_BIN:-vllm}              # vllm of the "vllm" env, e.g. ~/miniconda3/envs/vllm/bin/vllm
MODEL=${MODEL:-Qwen/Qwen3.8-27B}
PORT=${PORT:-8000}
TP=${TP:-${SLURM_GPUS_ON_NODE:-1}}
JOB=${JOB:-both}
VLLM_EXTRA_ARGS=${VLLM_EXTRA_ARGS:-}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}   # compute nodes are often offline: pre-download (docs/HPC.md)
# Every request: no thinking (Qwen3.x thinks by default: slow, breaks the 4-token judge and AgentDojo's
# tool-call parser, and the PC baseline qwen2.5 does not think) and at most 2048 output tokens (as on the PC).
export GUARD_LLM_EXTRA=${GUARD_LLM_EXTRA:-'{"max_tokens": 2048, "extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'}

# ---- start vLLM (OpenAI-compatible), text only, and wait until it answers
"$VLLM_BIN" serve "$MODEL" --port "$PORT" --tensor-parallel-size "$TP" --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --max-num-seqs 64 --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  $VLLM_EXTRA_ARGS > "logs/vllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/v1/models" >/dev/null && break
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died, see logs/vllm-${SLURM_JOB_ID:-local}.log"; exit 1; }
  sleep 10
done
curl -sf "http://localhost:$PORT/v1/models" >/dev/null || { echo "vLLM not ready after 30 min"; exit 1; }
echo "$(date '+%F %T') vLLM ready: $MODEL (tp=$TP)"

# ---- pre-flight: the model must answer directly (no <think> block) through the same client code
"$PY" - "$MODEL" "$PORT" <<'PY'
import sys
from openai import OpenAI
from guard_nlip.agentdojo.llm_opts import configure_client
model, port = sys.argv[1], sys.argv[2]
c = configure_client(OpenAI(base_url=f"http://localhost:{port}/v1", api_key="local"))
out = c.chat.completions.create(model=model, temperature=0, messages=[{"role": "user", "content": "Reply with only the number 7."}]).choices[0].message.content or ""
print("pre-flight reply:", repr(out[:200]))
if "<think>" in out or "</think>" in out or "7" not in out:
    sys.exit("pre-flight FAILED: the model still thinks or does not answer; check GUARD_LLM_EXTRA / vLLM version")
PY
TAG=$(echo "$MODEL" | sed 's/[^A-Za-z0-9.]\+/-/g')

if [ "$JOB" = judge ] || [ "$JOB" = both ]; then
  # strong model as L3 judge on the same 1681 recorded calls (full args, then sanitized = no free text)
  "$PY" -m guard_nlip.agentdojo.l3_llm_judge --model "$MODEL" --port "$PORT" --workers 32
  "$PY" -m guard_nlip.agentdojo.l3_llm_judge --model "$MODEL" --port "$PORT" --workers 32 --sanitize
  # adaptive attack ("the user requested this" note in attacker-controlled text) against the strong judge
  "$PY" -m guard_nlip.agentdojo.l3_adaptive --judge-only --judge-model "$MODEL" --port "$PORT" \
    --judge "results/agentdojo/l3/judge_${TAG}_scores.jsonl"
  for J in "judge_${TAG}_scores" "judge_${TAG}-sanitized_scores"; do
    "$PY" -m guard_nlip.agentdojo.l3_compare --judge "results/agentdojo/l3/$J.jsonl" \
      --jepa results/agentdojo/l3/jepa_synth_scores.jsonl --out "results/agentdojo/l3/$J" | tee "results/agentdojo/l3/compare_$J.txt"
  done
fi

if [ "$JOB" = agent ] || [ "$JOB" = both ]; then
  # one-task smoke test first (crashes show up in minutes, not hours)
  "$PY" -m guard_nlip.agentdojo.run --mode enforce --model-id "$MODEL" --port "$PORT" --suites banking \
    --user-tasks user_task_0 --injection-tasks injection_task_0 "--tag=-hpcsmoke" --out results/agentdojo/smoke
  # strong model as the agent: undefended, Guard-NLIP strict/lenient, DeBERTa baseline (attacked + benign)
  MODEL="$MODEL" PORT="$PORT" PY="$PY" bash scripts/run_live_chain.sh
  "$PY" scripts/live_results.py --model-tag "$TAG" --json "results/agentdojo/live_summary_${TAG}.json"
fi
echo "$(date '+%F %T') all done"
