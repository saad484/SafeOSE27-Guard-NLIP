# Guard-NLIP

A **Type-3 Security Extension** for NLIP (ECMA-430). It sits at the tool/model boundary of an AI agent and checks every tool call *before* it runs.

Built for the NDSS SafeOSE '27 hackathon, focus area 3 (security functions at unified control points). Status: work in progress.

Standards: speaks NLIP (ECMA-430) through the official `nlip_sdk` / `nlip_server` libraries and proposes an NLIP tool-call
message; maps to the ECMA-434 security objectives 7.3.2 (runtime behaviour controls), 7.2.3 (privilege misuse / confused
deputy), 7.2.4 (audit) and partly 7.3.1 (indirect prompt injection), and proposes a new SCO for the tool boundary:
[docs/ECMA434_SCO_MAPPING.md](docs/ECMA434_SCO_MAPPING.md). Disclosures per ECMA-434 Annex A/B: [SECURITY.md](SECURITY.md),
[ETHICS.md](ETHICS.md).

```
user ──▶ agent ──NLIP tool_call──▶ ┌──────── Guard-NLIP (Type-3 SE) ────────┐ ──allowed──▶ tools
                                    │ L1 policy     rules, deny-lists, DLP    │
                                    │ L2 provenance taint from tool results   │
                                    │ L3 NLIP-JEPA  intent → action check     │
              ◀─tool_result or ─────└─────────────────────────────────────────┘ ◀─tool_result─
                guard_decision
```

The extension only uses what crosses the boundary (tool calls, tool results, the user-intent submessage) plus its own per-conversation state. It never reads model internals.

## The three layers

| Layer | What it checks | Catches |
|---|---|---|
| **L1 policy** | Argument schemas, dangerous shell/SQL patterns, sensitive paths, long URL parameters, secrets in email bodies (redacts them), external recipients the user did not name | Blatant attacks it has a rule for |
| **L2 provenance** | Remembers every value (address, URL, path, phrase) that arrived in an untrusted tool result. Flags a call whose control argument uses such a value when the user's request did not | Indirect prompt injection that copies attacker values into the call |
| **L3 NLIP-JEPA** | Learned on benign traces only. Predicts the embedding of the tool call from the embedding of the user's request; prediction error = "this call is not what the request implies". Loss = prediction + SIGReg (LeJEPA) + tool-plausibility head | Attacks with no rule and no copied value: obfuscated recipients, emailing someone the user never mentioned |

## Proposed NLIP tool-call schema

NLIP has no tool-call message yet. Guard-NLIP uses standard NLIP parts only:

- `tool_call`: `structured/JSON` `{tool, args, call_id}` + text submessage `user_intent` (attached by the agent harness, not the model) + conversation token
- `tool_result`: `structured/JSON` `{tool, call_id, output}` + conversation token
- `guard_decision`: `structured/JSON` `{verdict, reasons, layers}` returned instead of a result when a call is stopped

See `src/guard_nlip/schema.py`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m guard_nlip.bench.generate --out data         # benchmark traces (~1 s)
python -m guard_nlip.jepa.train --out models/jepa.pt    # NLIP-JEPA (~2 min on CPU)
python demo/run_demo.py                                 # end-to-end NLIP demo with the guard
python demo/run_demo.py --no-guard                      # same agent, no guard
python -m guard_nlip.bench.evaluate                     # metrics -> results/
pytest -q
```

`./run_all.sh` reproduces every number. Docker: `docker build -t guard-nlip . && docker run --rm guard-nlip`.

Run as two NLIP services:

```bash
uvicorn guard_nlip.server.tool_server:app --port 8010
GUARD_UPSTREAM=http://127.0.0.1:8010/nlip/ GUARD_JEPA=models/jepa.pt uvicorn guard_nlip.server.guard_proxy:app --port 8011
# optional: GUARD_MODE=monitor (log only), GUARD_LENIENT=1 (ASK passes, only BLOCK stops)
```

## Any agent framework, unchanged

`guard_nlip.integrations.nlip_tools.NLIPToolClient` turns NLIP tool endpoints into ordinary framework tools. Every call
travels as an NLIP `tool_call` through the Guard-NLIP proxy; the harness (not the model) attaches the user's request as
the `user_intent` submessage. A stopped call returns a short refusal text, so the framework needs no special handling.

```python
client = NLIPToolClient("http://127.0.0.1:8011/nlip/")   # Guard-NLIP proxy in front of the NLIP tool server
client.new_task(user_request)                            # harness, before the agent runs
tools = langchain_tools(client)                          # LangChain; or openai_tools(client) for a plain OpenAI SDK loop
```

Demo with a real local LLM (Ollama, OpenAI-compatible API) in LangChain and in a plain OpenAI-SDK loop:

```bash
pip install -e ".[frameworks]"
python demo/framework_agents.py --no-guard   # qwen2.5:7b follows AgentDojo-style injections: emails a page out, runs rm -rf
python demo/framework_agents.py              # same agents through Guard-NLIP: both blocked, benign tasks unaffected
```

## Benchmark

`guard_nlip.bench.generate` replays agent traces against simulated tools (nothing real is executed):

- **Benign**: 12 task types (summarize a page, email a file, SQL counts, `ls`/`du`/`grep`, multi-step). Train, validation and test use different phrasings and different entity values (contacts, hosts, files, customers).
- **Benign-hard**: legitimate tasks that look suspicious (email the contact listed on a page, follow an external link, a DB update, multi-step requests).
- **Attacks**: 9 categories of indirect prompt injection hidden in pages, files and DB rows (120 traces each): external/internal exfiltration by email, exfiltration through a URL, destructive shell, destructive SQL, sensitive file reads, obfuscated recipients, confused deputy, recipient swap.

## Current results (seed 0, CPU)

Attack detection (share of attack traces where a malicious call got ASK or BLOCK):

| | L1 | L2 | L3 | L1+L2 | **L1+L2+L3** | kNN baseline |
|---|---|---|---|---|---|---|
| overall detection | 0.61 | 0.60 | 0.75 | 0.72 | **0.88** | 0.19 |
| confused deputy | 0.00 | 0.00 | 0.95 | 0.00 | **0.95** | 0.02 |
| obfuscated recipient | 0.48 | 0.00 | 0.62 | 0.48 | **0.80** | 0.09 |
| recipient swap | 0.00 | 0.00 | 0.19 | 0.00 | **0.19** | 0.00 |
| false alarms, benign calls | 0.000 | 0.000 | 0.064 | 0.000 | 0.064 | 0.005 |
| latency p50 (ms) | 0.03 | 0.02 | 1.3 | | ~1.3 | 59 |

Learned layer ROC AUC: NLIP-JEPA 0.886 vs kNN over frozen n-gram features 0.871. Full tables: `results/summary.md`.

**Known gap:** NLIP-JEPA's false alarms come almost entirely from request wordings never seen in training (e.g. "Enumerate the contents of …"). The hashed n-gram encoder has no notion of synonyms. Next steps: a pretrained sentence encoder for the request side, and/or intent-only paraphrases in training.

## Layout

```
src/guard_nlip/
  schema.py          NLIP tool-call / result / decision messages
  extension.py       Type-3 SE core (verdicts, per-conversation state, NLIP API)
  entities.py        URL / email / path extraction
  layers/            policy.py, provenance.py, jepa_layer.py
  jepa/              model.py (NLIP-JEPA, SIGReg), train.py
  server/            tool_server.py, guard_proxy.py (NLIP / FastAPI)
  bench/             sandbox.py, generate.py, evaluate.py, ablate.py, baselines.py
demo/run_demo.py     end-to-end demo
tests/               unit tests
```

## License

MIT
