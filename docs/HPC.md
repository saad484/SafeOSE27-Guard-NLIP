# Running the AgentDojo experiments on a GPU cluster (vLLM + SLURM)

The PC runs used `qwen2.5:7b` through Ollama. A cluster GPU node can serve a much stronger open model with
[vLLM](https://docs.vllm.ai) (OpenAI-compatible server). Everything stays on the cluster: no external API,
no data leaves the node, and the run is reproducible.

Two experiments:

| JOB | What | Input | Time (rough) |
|---|---|---|---|
| `judge` | Strong model as the L3 "LLM judge" on the 1,681 recorded calls (full args and sanitized), adaptive attack, comparison with L1+L2 and NLIP-JEPA | `results/agentdojo/l3/*.jsonl` (in the repo) | minutes |
| `agent` | Strong model as the **agent**: full live chain (undefended, Guard-NLIP strict / lenient, DeBERTa baseline; attacked + benign) | AgentDojo v1.2.1 | hours |

## 1. Setup (login node, has internet)

```bash
git clone https://github.com/saad484/SafeOSE27-Guard-NLIP.git && cd SafeOSE27-Guard-NLIP
conda create -n guard python=3.11 -y && conda activate guard
pip install -e ".[agentdojo,dev]" vllm          # pick the torch/CUDA build your cluster supports
python -m pytest -q tests

# compute nodes are often offline: download weights now
huggingface-cli download Qwen/Qwen2.5-72B-Instruct              # or the model you choose (below)
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2  # NLIP-JEPA encoder
huggingface-cli download protectai/deberta-v3-base-prompt-injection-v2   # DeBERTa baseline
```

Model choice (bf16 weights ≈ 2 bytes/parameter, plus KV cache):

| Model | GPUs (80 GB) | `--gres` / `TP` |
|---|---|---|
| `Qwen/Qwen2.5-72B-Instruct` | 2 (4 × 40 GB) | `gpu:2`, `TP=2` |
| `Qwen/Qwen2.5-72B-Instruct-AWQ` | 1 | `gpu:1`, `TP=1` |
| `meta-llama/Llama-3.3-70B-Instruct` (gated: accept the license on HF first) | 2 | `gpu:2`, `TP=2` |
| `Qwen/Qwen2.5-32B-Instruct` | 1 | `gpu:1`, `TP=1` |

Use the same model for every configuration of a run so the numbers are comparable.

## 2. Submit

Edit the `CHANGE_ME` lines (partition, account) and the environment lines in
`scripts/hpc/agentdojo_vllm.slurm`, then:

```bash
JOB=judge sbatch scripts/hpc/agentdojo_vllm.slurm          # quick: judge comparison first
JOB=agent sbatch scripts/hpc/agentdojo_vllm.slurm          # long: full live chain
MODEL=Qwen/Qwen2.5-32B-Instruct TP=1 JOB=judge sbatch --gres=gpu:1 scripts/hpc/agentdojo_vllm.slurm
```

The job starts `vllm serve` on `localhost:8000` (AgentDojo's `local` provider always connects to localhost, so
vLLM must run on the same node), waits until it answers, runs the experiments, and stops vLLM.
Logs: `logs/slurm-<job>.out`, `logs/vllm-<job>.log`, per-run logs in `logs/`.

AgentDojo caches finished tasks per pipeline name: if the job hits the time limit, resubmit and it resumes.

## 3. Results to bring back

```
results/agentdojo/l3/judge_<model>_scores.jsonl            # strong judge, full arguments
results/agentdojo/l3/judge_<model>-sanitized_scores.jsonl  # strong judge, no free text
results/agentdojo/l3/adaptive_<model>.json                 # adaptive attack on the strong judge
results/agentdojo/l3/compare_judge_*.txt                    # comparison tables
results/agentdojo/live_summary_<model>.json                # agent run: utility / ASR per configuration
runs/agentdojo/local-<model>-*/                             # raw traces (git-ignored; tar them for the artifact)
```

`<model>` is the model id with non-alphanumerics replaced by `-`, e.g. `Qwen-Qwen2.5-72B-Instruct`.
