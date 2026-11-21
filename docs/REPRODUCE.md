# Reproducing the paper

Every number in `paper/main.tex` comes from a file in `results/`, produced by a command below.

```bash
pip install -e ".[dev,agentdojo,frameworks]"
./run_all.sh            # fast path, no LLM: 18 min on an RTX 4080; 81 min on CPU only (both measured on clean copies)
./run_all.sh --quick    # scaled-down for CPU-only machines: NLIP-JEPA seed 0 only, ablation read from results/
./run_all.sh --full     # also the LLM-dependent experiments (Ollama, GPU, hours)
```

Exact versions of a verified clean install: `requirements-lock.txt`. Optional: the official NLIP client
(`pip install --no-deps git+https://github.com/nlip-project/nlip_client.git`); without it the same HTTP exchange is
made directly. `run_all.sh` uses `python` by default; set `PY=/path/to/python` to use another interpreter. On Windows, run it from Git Bash.

## What needs what

| Needs | Steps |
|---|---|
| CPU only (GPU optional), Python 3.10+ | own benchmark, every live-AgentDojo statistic from the saved traces, per-call AUCs, figures |
| Ollama serving `qwen2.5-7b-16k-max2k` (`configs/ollama/qwen2.5-7b-16k-max2k.Modelfile`, i.e. qwen2.5:7b with `num_ctx 16384`, `num_predict 2048`), about 6 GB of VRAM | LLM judge, adaptive attack, InjecAgent judge, live AgentDojo runs, framework demo |
| Internet (once) | MiniLM encoder from Hugging Face; `scripts/fetch_external.sh` for InjecAgent (MIT) and ToolACE (Apache-2.0), which are not redistributed here |

The live AgentDojo traces (5 configurations, 5,405 runs) ship as `results/agentdojo/traces.tar.xz` (0.8 MB);
`python scripts/pack_traces.py unpack` restores them to `runs/agentdojo/`. Strings in RapidAPI key format that the 7B
agent hallucinated into some tool arguments are replaced by `REDACTED_RAPIDAPI_KEY`; no metric depends on them (checked:
`live_stats.py` gives identical output on the original and the redacted traces).

## Paper item -> command -> output

| Paper | Command | Output | LLM? |
|---|---|---|---|
| Table 2, Fig. 2a (utility, ASR per suite) | `python scripts/live_results.py --json results/agentdojo/live_summary.json` | `results/agentdojo/live_summary.json` | no (saved traces) |
| RQ1 intervals, paired tests, false alarms, L1/L2 latency | `python scripts/live_stats.py` | `results/agentdojo/live_stats.json` | no |
| Table 3 false alarms (judge 0.17, L1+L2 0.07) | `python -m guard_nlip.agentdojo.l3_compare --jepa results/agentdojo/l3/jepa_synth_scores.jsonl` | `results/agentdojo/l3/compare.md` | no (saved scores) |
| Table 3, Fig. 2b (adaptive attack) | `python -m guard_nlip.agentdojo.l3_adaptive` | `results/agentdojo/l3/adaptive.json`, `adaptive_*.jsonl` | yes (judge) |
| Table 4b (AgentDojo AUCs, incl. training-free) | `python -m guard_nlip.agentdojo.l3_auc` | `results/agentdojo/l3/auc.json` | no (saved scores) |
| Judge scores used above | `python -m guard_nlip.agentdojo.l3_llm_judge --model qwen2.5-7b-16k-max2k [--sanitize]` | `results/agentdojo/l3/judge_*_scores.jsonl` | yes |
| NLIP-JEPA scores on AgentDojo calls (CV by user task) | `python -m guard_nlip.agentdojo.l3_jepa` and `... --extra-train data/train.jsonl --epochs 8 --tag jepa_synth` | `results/agentdojo/l3/jepa_scores.jsonl`, `jepa_synth_scores.jsonl` | no (GPU helps) |
| Table 4a, App. B (own benchmark, 3 seeds, training-free) | `run_all.sh` step 1 (`bench.generate`, `jepa.train --seed s`, `bench.evaluate --zero-shot`, `bench.zeroshot`) | `results/minilm/seed{0,1,2}/summary.md`, `results/minilm/zeroshot.json` | no |
| SIGReg ablation (hash encoder) | `python -m guard_nlip.bench.ablate --data data --out results/ablation.json` | `results/ablation.json` | no |
| Table 4c, App. C (InjecAgent) | `bash scripts/fetch_external.sh && python -m guard_nlip.bench.injecagent` | `results/injecagent/summary.json` | yes (judge column only; `--no-judge` skips it) |
| Table 4d, App. C (tool-output NLIP-JEPA) | `python -m guard_nlip.agentdojo.l3d_dataset && python -m guard_nlip.agentdojo.l3d_eval --split loso` | `results/agentdojo/l3d/loso_summary.json` | no (GPU helps) |
| RQ4 (three frameworks) | `python demo/framework_agents.py [--no-guard]` | `results/frameworks/{guarded,no_guard}.txt` | yes (the agent) |
| Live AgentDojo runs themselves | `bash scripts/run_live_chain.sh` (about 3 h on an RTX 4080) | `runs/agentdojo/` | yes (the agent) |
| Figure 2 | `python paper/figures/make_results_fig.py` | `paper/figures/results.pdf` | no |

LLM-judge scores are cached per call: to re-query the model, delete the corresponding `judge_*_scores.jsonl` first.

## Determinism

Seeds are fixed (benchmark generator seed 0; NLIP-JEPA seeds 0-2). Two checks, each on a copy holding only the files git
ships (no data, models or traces):

| | GPU (RTX 4080, torch 2.11 + CUDA 12.8, our dev environment) | CPU only (new env from `pyproject.toml`: torch 2.15 CPU, transformers 5.24) |
|---|---|---|
| `./run_all.sh` | 18 min, exit 0 | 81 min (the figure step then needed `matplotlib`, now in the `agentdojo` extra) |
| AgentDojo statistics (Tables 2-3), AgentDojo AUCs (Table 4b), training-free scorer, L1+L2, SIGReg ablation | identical | identical |
| NLIP-JEPA on our benchmark (Table 4a, App. B), seeds 0 / 1 / 2 | identical to the paper | false alarms 0.029 / 0.096 / 0.028 (paper: 0.011 / 0.059 / 0.051); AUC 0.862 / 0.845 / 0.844 (paper: 0.875 / 0.851 / 0.858); confused deputy 1.00 for every seed |

Training a neural network is not bit-identical across devices and library versions; the paper reports both ranges.
LLM outputs (agent, judge) depend on the Ollama build and are not bit-reproducible either; the saved traces and scores
are what the paper reports, and every statistic computed from them is exact.
