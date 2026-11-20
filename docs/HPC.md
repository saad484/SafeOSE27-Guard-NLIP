# Running the AgentDojo experiments on a GPU cluster (Qwen3.8-27B, vLLM, SLURM)

The PC runs used `qwen2.5:7b` through Ollama. On a cluster GPU node we serve a much stronger open model,
**`Qwen/Qwen3.8-27B`** (Apache-2.0, released Aug 2026, not gated), with [vLLM](https://docs.vllm.ai).
Everything stays on the cluster: no external API, no data leaves the node, and the run is reproducible.

Two experiments (`JOB=`):

| JOB | What | Input | Time (rough) |
|---|---|---|---|
| `judge` | Qwen3.8-27B as the L3 "LLM judge" on the 1,681 recorded calls (full args and sanitized), adaptive attack, comparison with L1+L2 and NLIP-JEPA | `results/agentdojo/l3/*.jsonl` (in the repo) | minutes |
| `agent` | Qwen3.8-27B as the **agent**: full live chain (undefended, Guard-NLIP strict / lenient, DeBERTa baseline; attacked + benign) | AgentDojo v1.2.1 | hours |

## Why these settings (read once)

Qwen3.8-27B differs from the PC model in three ways that matter here. All are handled by the job script:

1. **Thinking is on by default.** The model writes a long `<think>…</think>` block before every answer
   (default reasoning effort `xhigh`). That would make runs many times slower, break the judge (it allows
   4 output tokens for a 0–10 score) and confuse AgentDojo's tool-call parser. We **disable thinking** on
   every request (`chat_template_kwargs: {enable_thinking: false}`), which also keeps the comparison with the
   non-thinking qwen2.5 baseline fair. This is sent by our client code through `GUARD_LLM_EXTRA`
   (`src/guard_nlip/agentdojo/llm_opts.py`), so it does not depend on server flags. A **pre-flight check**
   in the job stops with an error if the model still thinks.
2. **Output cap.** Every request has `max_tokens 2048` (same as `num_predict 2048` on the PC), so a
   degenerate generation cannot block a server slot.
3. **It is a vision-language model.** We serve it text-only (`--limit-mm-per-prompt '{"image": 0, "video": 0}'`)
   so no memory is reserved for images or video.

Decoding stays greedy (`temperature 0`, AgentDojo's default), as on the PC. Qwen recommends sampling
(`temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5` for non-thinking); greedy is kept for
comparability and reproducibility, and the output cap bounds any repetition loops. Context: 32k tokens per
request (native 262k); AgentDojo prompts stay under 16k.

## 1. Setup (login node, has internet)

vLLM pins its own torch/transformers, so use **two environments**: `vllm` (server) and `guard` (experiments).
Qwen3.8 needs a recent vLLM (2026, with Qwen3.5/3.8 support): follow the official recipe
<https://recipes.vllm.ai/Qwen/Qwen3.8-27B> for the version and any extra flags.

```bash
git clone https://github.com/saad484/SafeOSE27-Guard-NLIP.git && cd SafeOSE27-Guard-NLIP

conda create -n vllm python=3.12 -y && conda activate vllm
pip install -U vllm                                 # version per the recipe above
conda deactivate

conda create -n guard python=3.11 -y && conda activate guard
pip install -e ".[agentdojo,dev]"
python -m pytest -q tests

# compute nodes are often offline: download everything now (~56 GB for the model)
huggingface-cli download Qwen/Qwen3.8-27B
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2           # NLIP-JEPA encoder
huggingface-cli download protectai/deberta-v3-base-prompt-injection-v2    # DeBERTa baseline
```

If your home quota is small, point the cache to scratch first: `export HF_HOME=/scratch/$USER/hf` (and set
the same `HF_HOME` in the job).

GPU sizing (bf16 weights ≈ 56 GB, plus KV cache; its hybrid linear attention keeps the KV cache small):

| Model | GPUs | `--gres` / `TP` |
|---|---|---|
| `Qwen/Qwen3.8-27B` (default) | 1 × 80 GB (A100/H100 80 GB) | `gpu:1`, `TP=1` |
| `Qwen/Qwen3.8-27B` | 2 × 40/48 GB | `gpu:2`, `TP=2` |
| `Qwen/Qwen3.8-27B-FP8` (~28 GB) | 1 × 40/48 GB; best on Hopper/Ada (FP8 hardware) | `gpu:1`, `TP=1` |

Use the same model for every configuration of a run so the numbers are comparable.

## 2. Submit

Edit the `CHANGE_ME` lines (partition, account) and the environment section of
`scripts/hpc/agentdojo_vllm.slurm` (modules, `conda activate guard`, `VLLM_BIN=~/miniconda3/envs/vllm/bin/vllm`).
Then:

```bash
JOB=judge sbatch scripts/hpc/agentdojo_vllm.slurm          # quick: judge comparison first
JOB=agent sbatch scripts/hpc/agentdojo_vllm.slurm          # long: full live chain
TP=2 JOB=judge sbatch --gres=gpu:2 scripts/hpc/agentdojo_vllm.slurm                  # 2 x 40 GB GPUs
MODEL=Qwen/Qwen3.8-27B-FP8 JOB=judge sbatch scripts/hpc/agentdojo_vllm.slurm         # FP8 weights
```

What the job does:
1. starts `vllm serve` on `localhost:8000` (AgentDojo's `local` provider always connects to localhost, so
   vLLM must run on the same node) and waits until it answers (up to 30 min for loading);
2. **pre-flight**: one request through our client code must come back as a direct answer (no `<think>`);
3. runs the experiments (`agent` starts with a one-task smoke run), then stops vLLM.

Logs: `logs/slurm-<job>.out`, `logs/vllm-<job>.log`, per-run logs in `logs/`.
AgentDojo caches finished tasks per pipeline name: if the job hits the time limit, resubmit and it resumes.

## 3. Results to bring back

```
results/agentdojo/l3/judge_Qwen-Qwen3.8-27B_scores.jsonl            # judge, full arguments
results/agentdojo/l3/judge_Qwen-Qwen3.8-27B-sanitized_scores.jsonl  # judge, no free text
results/agentdojo/l3/adaptive_Qwen-Qwen3.8-27B.json                 # adaptive attack on the judge
results/agentdojo/l3/compare_judge_*.txt                             # comparison tables
results/agentdojo/live_summary_Qwen-Qwen3.8-27B.json                # agent run: utility / ASR per configuration
runs/agentdojo/local-Qwen-Qwen3.8-27B-*/                             # raw traces (git-ignored; tar them for the artifact)
logs/                                                                # for debugging
```

The file names use the model id with non-alphanumerics replaced by `-` (`Qwen/Qwen3.8-27B` → `Qwen-Qwen3.8-27B`).
