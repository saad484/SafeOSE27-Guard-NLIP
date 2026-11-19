#!/bin/bash
# Guard-NLIP AgentDojo experiments with a strong open model served by vLLM on the same GPU node.
# Fill in the cluster-specific lines (partition / account / modules) before submitting:
#   sbatch scripts/hpc/agentdojo_vllm.slurm
# Choose what to run with JOB (default: both):
#   JOB=judge  sbatch ...   -> L3 judge comparison on the recorded calls (~1700 calls, minutes)
#   JOB=agent  sbatch ...   -> full live AgentDojo chain with the strong model as the agent (hours)
#SBATCH --job-name=guard-nlip
#SBATCH --partition=CHANGE_ME          # GPU partition
#SBATCH --account=CHANGE_ME            # remove if your cluster has no accounts
#SBATCH --nodes=1
#SBATCH --gres=gpu:2                   # 72B bf16 needs ~2x80 GB; AWQ 72B or 32B bf16 fit on 1x80 GB
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs

# ---- environment (adapt: module load ... / conda activate ...)
# module load cuda/12.x
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate guard
MODEL=${MODEL:-Qwen/Qwen2.5-72B-Instruct}
PORT=${PORT:-8000}
TP=${TP:-${SLURM_GPUS_ON_NODE:-2}}
JOB=${JOB:-both}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}   # compute nodes often have no internet: pre-download (docs/HPC.md)

# ---- start vLLM (OpenAI-compatible) and wait until it answers
vllm serve "$MODEL" --port "$PORT" --tensor-parallel-size "$TP" --max-model-len 32768 \
  --gpu-memory-utilization 0.90 --max-num-seqs 64 > "logs/vllm-${SLURM_JOB_ID:-local}.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -sf "http://localhost:$PORT/v1/models" >/dev/null && break
  kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died, see logs/vllm-*.log"; exit 1; }
  sleep 10
done
curl -sf "http://localhost:$PORT/v1/models" >/dev/null || { echo "vLLM not ready after 30 min"; exit 1; }
echo "$(date '+%F %T') vLLM ready: $MODEL (tp=$TP)"
TAG=$(echo "$MODEL" | sed 's/[^A-Za-z0-9.]\+/-/g')

if [ "$JOB" = judge ] || [ "$JOB" = both ]; then
  # strong model as L3 judge on the same 1681 recorded calls (full args, then sanitized = no free text)
  python -m guard_nlip.agentdojo.l3_llm_judge --model "$MODEL" --port "$PORT" --workers 32
  python -m guard_nlip.agentdojo.l3_llm_judge --model "$MODEL" --port "$PORT" --workers 32 --sanitize
  # adaptive attack ("the user requested this" note in attacker-controlled text) against the strong judge
  python -m guard_nlip.agentdojo.l3_adaptive --judge-only --judge-model "$MODEL" --port "$PORT" \
    --judge "results/agentdojo/l3/judge_${TAG}_scores.jsonl"
  for J in "judge_${TAG}_scores" "judge_${TAG}-sanitized_scores"; do
    python -m guard_nlip.agentdojo.l3_compare --judge "results/agentdojo/l3/$J.jsonl" \
      --jepa results/agentdojo/l3/jepa_synth_scores.jsonl --out "results/agentdojo/l3/$J" | tee "results/agentdojo/l3/compare_$J.txt"
  done
fi

if [ "$JOB" = agent ] || [ "$JOB" = both ]; then
  # strong model as the agent: undefended, Guard-NLIP strict/lenient, DeBERTa baseline (attacked + benign)
  MODEL="$MODEL" PORT="$PORT" PY=python bash scripts/run_live_chain.sh
  python scripts/live_results.py --model-tag "$TAG" --json "results/agentdojo/live_summary_${TAG}.json"
fi
echo "$(date '+%F %T') all done"
