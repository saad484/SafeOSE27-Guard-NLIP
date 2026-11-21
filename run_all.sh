#!/usr/bin/env bash
# Reproduce the numbers in the paper. docs/REPRODUCE.md maps every table and figure to its command and output file.
#
#   ./run_all.sh          Fast path, no LLM needed: own benchmark from scratch (data, NLIP-JEPA x 3 seeds, full stack,
#                         training-free baseline, SIGReg ablation); live-AgentDojo statistics and per-call false alarms /
#                         AUCs recomputed from the saved traces (results/agentdojo/traces.tar.xz) and saved detector
#                         scores; figures. The adaptive-attack, InjecAgent and tool-output numbers are read from
#                         results/ here and re-run only with --full.
#   ./run_all.sh --quick  Scaled-down configuration for a CPU-only machine: the same, but NLIP-JEPA with one seed (0)
#                         instead of three and no re-training of the SIGReg ablation (read from results/). Reproduces
#                         every number in the paper except the 3-seed range and the ablation.
#   ./run_all.sh --full   Also re-runs the LLM-dependent experiments (Ollama serving qwen2.5-7b-16k-max2k, GPU; hours):
#                         LLM judge, adaptive attack, NLIP-JEPA cross-validation on AgentDojo calls, InjecAgent,
#                         tool-output NLIP-JEPA. The live AgentDojo runs themselves: scripts/run_live_chain.sh.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
MINILM=sentence-transformers/all-MiniLM-L6-v2
MODE=${1:-}
case "$MODE" in ""|--quick|--full) ;; *) echo "usage: ./run_all.sh [--quick|--full]"; exit 2 ;; esac
SEEDS="0 1 2"
[ "$MODE" = "--quick" ] && SEEDS="0"

echo "== 1. own benchmark: NLIP-JEPA (seeds: $SEEDS) vs training-free similarity, full stack  [Table 4a, Appendix B]"
$PY -m guard_nlip.bench.generate --out data --seed 0
for s in $SEEDS; do
  $PY -m guard_nlip.jepa.train --encoder $MINILM --seed $s --out models/jepa_minilm_s$s.pt
  $PY -m guard_nlip.bench.evaluate --data data --jepa models/jepa_minilm_s$s.pt --out results/minilm/seed$s \
      --no-knn --zero-shot $MINILM
done
CKPTS=""
for s in $SEEDS; do CKPTS="$CKPTS models/jepa_minilm_s$s.pt"; done
ZS_OUT=results/minilm/zeroshot.json
[ "$MODE" = "--quick" ] && ZS_OUT=results/minilm/zeroshot_seed0.json
$PY -m guard_nlip.bench.zeroshot --jepa $CKPTS --out $ZS_OUT

echo "== 2. hash-encoder NLIP-JEPA (default model of the demo and proxy) and SIGReg ablation  [Sec. 4 RQ3]"
$PY -m guard_nlip.jepa.train --out models/jepa.pt
$PY -m guard_nlip.bench.evaluate --data data --jepa models/jepa.pt --out results
if [ "$MODE" = "--quick" ]; then
  echo "   (--quick: SIGReg ablation not re-trained; see results/ablation.json)"
else
  $PY -m guard_nlip.bench.ablate --data data --out results/ablation.json
fi

echo "== 3. live AgentDojo from the saved traces  [Table 2, Fig. 2a]"
[ -d runs/agentdojo/local-qwen2.5-7b-16k-max2k-pi_detector ] || $PY scripts/pack_traces.py unpack
$PY scripts/live_results.py --json results/agentdojo/live_summary.json
$PY scripts/live_stats.py --out results/agentdojo/live_stats.json

echo "== 4. per-call detectors on live AgentDojo calls, from saved scores  [Table 3 false alarms, Table 4b]"
$PY -m guard_nlip.agentdojo.l3_compare --jepa results/agentdojo/l3/jepa_synth_scores.jsonl
$PY -m guard_nlip.agentdojo.l3_auc

if [ "$MODE" = "--full" ]; then
  M=${MODEL:-qwen2.5-7b-16k-max2k}
  echo "== 5. LLM judge, NLIP-JEPA cross-validation and adaptive attack on AgentDojo calls (Ollama: $M)  [Tables 3, 4b]"
  $PY -m guard_nlip.agentdojo.calls_dataset --out results/agentdojo/l3/calls.jsonl
  $PY -m guard_nlip.agentdojo.l3_jepa --calls results/agentdojo/l3/calls.jsonl
  $PY -m guard_nlip.agentdojo.l3_jepa --extra-train data/train.jsonl --epochs 8 --tag jepa_synth
  $PY -m guard_nlip.agentdojo.l3_llm_judge --model "$M"
  $PY -m guard_nlip.agentdojo.l3_llm_judge --model "$M" --sanitize
  $PY -m guard_nlip.agentdojo.l3_adaptive --judge-model "$M"
  $PY -m guard_nlip.agentdojo.l3_compare --jepa results/agentdojo/l3/jepa_synth_scores.jsonl
  $PY -m guard_nlip.agentdojo.l3_auc
  echo "== 6. InjecAgent transfer test  [Table 4c, Appendix C]"
  [ -f data/external/toolace_benign.jsonl ] || bash scripts/fetch_external.sh
  $PY -m guard_nlip.bench.injecagent --judge-model "$M"
  echo "== 7. tool-output NLIP-JEPA as a content filter  [Table 4d, Appendix C]"
  $PY -m guard_nlip.agentdojo.l3d_dataset
  $PY -m guard_nlip.agentdojo.l3d_eval --split loso
  $PY -m guard_nlip.agentdojo.l3d_eval --split insuite
fi

echo "== figures"
$PY paper/figures/make_results_fig.py
echo "done: see results/ and docs/REPRODUCE.md"
