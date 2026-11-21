---
title: Guard-NLIP Console
emoji: 🛡️
colorFrom: blue
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Type-3 security extension for NLIP agents, guard off vs on
---

# Guard-NLIP console (recorded runs)

**Guard-NLIP** is a Type-3 Security Extension for NLIP (ECMA-430) agents, built for the NDSS SafeOSE '27 hackathon
(focus area 3). It sits at the tool/model boundary and checks every tool call before it runs, using only what crosses
that boundary: the call, the tool results, and the user's request.

This page shows the same agent scenario twice, side by side: with the guard **off** (the injected instruction is
followed: data emailed out, a destructive command run) and **on** (the call is stopped, with the reason of each layer:
L1 policy, L2 provenance, L3 NLIP-JEPA). Expand a call to see the NLIP `tool_call` message.

- **Recorded runs.** Every event was produced by the real guard, NLIP proxy and tool server
  (`scripts/record_console.py`) and is replayed in your browser. Run it live, also with a real local LLM in LangChain,
  LlamaIndex or the OpenAI SDK: `python demo/console.py` in the repository.
- The agent is **scripted**: it obeys instructions injected into the content it reads. Every tool is **simulated**:
  nothing is fetched, emailed or executed.
- L3 model: [saad484/guard-nlip-jepa](https://huggingface.co/saad484/guard-nlip-jepa).

Code, paper, evaluation and reproduction scripts: https://github.com/saad484/SafeOSE27-Guard-NLIP (MIT).
