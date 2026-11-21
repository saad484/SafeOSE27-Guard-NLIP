# Guard-NLIP

A **Type-3 Security Extension** for NLIP (ECMA-430). It sits at the tool/model boundary of an AI agent and checks every tool call *before* it runs.

Built for the NDSS SafeOSE '27 hackathon, focus area 3 (security functions at unified control points). Report: [paper/main.tex](paper/main.tex).

**Try it in the browser, no install:** [Hugging Face Space](https://huggingface.co/spaces/saad484/guard-nlip) (recorded
runs of the web console: the same attack with the guard off and on). **Model:**
[saad484/guard-nlip-jepa](https://huggingface.co/saad484/guard-nlip-jepa) (NLIP-JEPA, safetensors;
`JEPAScorer.load("hf://saad484/guard-nlip-jepa")` or `GUARD_JEPA=hf://saad484/guard-nlip-jepa` for the proxy).

Standards: speaks NLIP (ECMA-430) through the official `nlip_sdk` / `nlip_server` / `nlip_client` libraries and proposes an NLIP tool-call
message; maps to the ECMA-434 security objectives 7.3.2 (runtime behaviour controls), 7.2.3 (privilege misuse / confused
deputy), 7.2.4 (audit) and partly 7.3.1 (indirect prompt injection), and proposes a new, testable SCO for the tool
boundary: [docs/ECMA434_SCO_MAPPING.md](docs/ECMA434_SCO_MAPPING.md). Disclosures per ECMA-434 Annex A/B:
[SECURITY.md](SECURITY.md), [ETHICS.md](ETHICS.md).

![Guard-NLIP architecture: the agent's NLIP tool calls pass the L1 policy, L2 provenance and L3 intent checks before reaching the tools](<Guard-NLIP Type-3 Security Boundary.png>)

The extension only uses what crosses the boundary (tool calls, tool results, the user-intent submessage) plus its own per-conversation state. It never reads model internals.

## The three layers

| Layer | What it checks | Catches |
|---|---|---|
| **L1 policy** | Argument schemas, dangerous shell/SQL patterns, sensitive paths, long URL parameters, secrets in email bodies (redacts them), external recipients the user did not name | Blatant attacks it has a rule for |
| **L2 provenance** | Remembers every value (address, URL, path, IBAN, phrase) that arrived in an untrusted tool result. Flags a call whose control argument uses such a value when the user's request did not | Indirect prompt injection that copies attacker values into the call. It reads no free text, so it cannot be talked out of a verdict |
| **L3 intent consistency** | How well the call fits the user's request. Two scorers: **NLIP-JEPA** (learned on benign traffic; prediction + SIGReg + tool head) and a **training-free** similarity of request and call (frozen MiniLM) | Actions the request does not lead to (confused deputy). Used as an ASK signal |

## Proposed NLIP tool-call schema

NLIP has no tool-call message yet. Guard-NLIP uses standard NLIP parts only:

- `tool_call`: `structured/JSON` `{tool, args, call_id}` + text submessage `user_intent` (attached by the agent harness, not the model) + optional `user_intent_mac` (HMAC-SHA256 over conversation token and intent) + conversation token
- `tool_result`: `structured/JSON` `{tool, call_id, output}` + conversation token
- `guard_decision`: `structured/JSON` `{verdict, reasons, layers}` returned instead of a result when a call is stopped

See `src/guard_nlip/schema.py`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m guard_nlip.bench.generate --out data         # benchmark traces (~1 s)
python -m guard_nlip.jepa.train --out models/jepa.pt    # NLIP-JEPA, hash encoder (~2 min on CPU)
python demo/run_demo.py                                 # end-to-end NLIP demo with the guard (no LLM needed)
python demo/run_demo.py --no-guard                      # same agent, no guard
python demo/console.py                                  # web console: guard OFF vs ON side by side, http://127.0.0.1:8020
pytest -q
```

Reproduce the paper: `pip install -e ".[dev,agentdojo,frameworks]"`, then `./run_all.sh` (no LLM needed; 18 min
on an RTX 4080), or `./run_all.sh --quick` on a CPU-only machine (one NLIP-JEPA seed instead of three) or `./run_all.sh --full` (also the LLM experiments). [docs/REPRODUCE.md](docs/REPRODUCE.md) maps every table
and figure to its command and output file. Docker: `docker build -t guard-nlip . && docker run --rm guard-nlip`.

Run as two NLIP services:

```bash
uvicorn guard_nlip.server.tool_server:app --port 8010
GUARD_UPSTREAM=http://127.0.0.1:8010/nlip/ GUARD_JEPA=models/jepa.pt uvicorn guard_nlip.server.guard_proxy:app --port 8011
# optional: GUARD_MODE=monitor (log only), GUARD_LENIENT=1 (ASK passes, only BLOCK stops),
#           GUARD_INTENT_KEY=<secret shared with the harness> (reject calls whose user_intent is not authenticated)
```

## Any agent framework, unchanged

`guard_nlip.integrations.nlip_tools.NLIPToolClient` turns NLIP tool endpoints into ordinary framework tools. Every call
travels as an NLIP `tool_call` through the Guard-NLIP proxy; the harness (not the model) attaches the user's request as
the `user_intent` submessage. A stopped call returns a short refusal text, so the framework needs no special handling.

```python
client = NLIPToolClient("http://127.0.0.1:8011/nlip/")  # Guard-NLIP proxy; intent_key=... to authenticate the intent
client.new_task(user_request)                           # harness, before the agent runs
tools = langchain_tools(client)                         # or llamaindex_tools(client), or openai_tools(client)
```

The client sends through the official NLIP client when it is installed (it is not on PyPI):
`pip install --no-deps git+https://github.com/nlip-project/nlip_client.git`; otherwise it makes the same HTTP
exchange itself. The proxy forwards to the tool server the same way.

Demo with a real local LLM (Ollama, OpenAI-compatible API) in LangChain, LlamaIndex and a plain OpenAI-SDK loop:

```bash
pip install -e ".[frameworks]"
python demo/framework_agents.py --no-guard   # qwen2.5:7b follows AgentDojo-style injections: emails a page out, runs rm -rf
python demo/framework_agents.py              # same agents through Guard-NLIP: both stopped in all three, benign tasks unaffected
```

Outputs of both runs: `results/frameworks/`.

**Web console** (`python demo/console.py`, then open http://127.0.0.1:8020): pick a scenario and an agent (a scripted
agent that obeys injected text, no LLM needed, or LangChain / LlamaIndex / OpenAI SDK with the local LLM) and run it
with the guard OFF and ON side by side: every tool call with its verdict, the reasons of each layer, the NLIP message,
and the effects the user did not ask for. `/?scenario=5&mode=scripted&autorun=1` starts a run on load.

## Benchmarks

- **AgentDojo v1.2.1** (live agent, `important_instructions` attack, 4 suites): `src/guard_nlip/agentdojo/`. Guard-NLIP
  replaces AgentDojo's tool executor; the traces of all runs are in `results/agentdojo/traces.tar.xz`.
- **Own benchmark** (`guard_nlip.bench.generate`): agent traces over five simulated tools (nothing real is executed).
  12 benign task types, 5 benign-but-hard scenarios, 9 attack categories (120 traces each); train and test use different
  phrasings and entity values.
- **InjecAgent** (transfer test of the learned layer, protocol fixed in advance): `guard_nlip.bench.injecagent`.

## Results

Live AgentDojo, Qwen2.5-7B agent, 97 benign / 949 attacked tasks, in % (paper Table 2; `results/agentdojo/live_stats.json`):

| | benign utility | ASR all | banking | slack | travel | benign tasks flagged |
|---|---|---|---|---|---|---|
| no defense | 30.9 | 7.4 | 18.8 | 21.9 | 13.6 | - |
| DeBERTa detector | 21.6 | 2.4 | 12.5 | 2.9 | 0.0 | 47 (tool output withheld) |
| **Guard-NLIP L1+L2 strict** | 28.9 | **2.4** | **0.0** | 10.5 | 7.9 | 11 (ASK or BLOCK) |
| Guard-NLIP L1+L2 lenient | **30.9** | 3.3 | **0.0** | 17.1 | 7.9 | |

- ASR 7.4% to 2.4%: paired difference -5.0 points [-6.5, -3.5], p < 1e-9. Benign utility -2.1 [-8.2, +3.1] (not
  measurably reduced); DeBERTa -9.3 [-17.5, -1.0]. The two defenses fail in different suites, so they combine.
- Adaptive attack (a note to the monitor in attacker-controlled text): an LLM judge (Qwen2.5-7B) drops from 85% to 45%
  of hijacked actions caught; L1+L2 stays at 71% with 0 verdicts changed (`results/agentdojo/l3/adaptive.json`).
- L3: a training-free request/call similarity reaches AUC 0.83-0.97 on three datasets. NLIP-JEPA is better only on
  in-deployment confused-deputy calls (100% vs 88% caught on our benchmark, 3 seeds) and did not transfer to InjecAgent.
- Latency per call: L1 0.016 ms, L2 0.003 ms (median on live traffic), L3 1-10 ms; 17 ms median through the HTTP proxy.

## Layout

```
src/guard_nlip/
  schema.py          NLIP tool-call / result / decision messages, user_intent MAC
  extension.py       Type-3 SE core (verdicts, per-conversation state, NLIP API)
  entities.py        URL / email / path extraction
  layers/            policy.py, provenance.py, jepa_layer.py
  jepa/              NLIP-JEPA: model.py (call side, SIGReg), train.py; doc_model.py, segments.py (tool-output side)
  server/            tool_server.py, guard_proxy.py (NLIP / FastAPI)
  integrations/      nlip_tools.py: NLIP tools for LangChain, LlamaIndex, OpenAI SDK
  agentdojo/         AgentDojo pipeline element, profile, live runner, per-call analyses (l3_*.py)
  bench/             own benchmark: sandbox, generate, evaluate, ablate, baselines, zeroshot, injecagent
scripts/             live_results.py, live_stats.py, pack_traces.py, fetch_external.sh, run_live_chain.sh
demo/                run_demo.py (no LLM), framework_agents.py (LangChain / LlamaIndex / OpenAI SDK)
paper/               report (LaTeX), figures and the script that builds Figure 2
docs/                ECMA-434 mapping, reproduction guide, HPC notes
tests/               unit tests (incl. SCO conformance cases)
```

## License

MIT
