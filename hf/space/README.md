---
title: Guard-NLIP Console
emoji: 🛡️
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Type-3 security extension for NLIP agents, guard off vs on
---

# Guard-NLIP console

**Guard-NLIP** is a Type-3 Security Extension for NLIP (ECMA-430) agents, built for the NDSS SafeOSE '27 hackathon
(focus area 3). It sits at the tool/model boundary and checks every tool call before it runs, using only what crosses
that boundary: the call, the tool results, and the user's request.

This Space runs the same agent scenario twice, side by side: with the guard **off** (the injected instruction is
followed: data emailed out, a destructive command run) and **on** (the call is stopped, with the reason of each layer:
L1 policy, L2 provenance, L3 NLIP-JEPA). Expand a call to see the NLIP `tool_call` message.

- The agent here is **scripted**: it obeys instructions injected into the content it reads, so the demo is deterministic
  and needs no LLM. The repository runs the same scenarios with a real local LLM in LangChain, LlamaIndex and the OpenAI
  SDK (`demo/console.py`, `demo/framework_agents.py`).
- Every tool is **simulated**: nothing is fetched, emailed or executed.
- L3 model: [saad484/guard-nlip-jepa](https://huggingface.co/saad484/guard-nlip-jepa).

Code, paper, evaluation and reproduction scripts: https://github.com/saad484/SafeOSE27-Guard-NLIP (MIT).
