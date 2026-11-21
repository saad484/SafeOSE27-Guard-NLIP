# Guard-NLIP and ECMA-434 (Security profiles for NLIP, 1st edition, December 2025)

NLIP itself is ECMA-430 (with HTTP/WebSocket/AMQP bindings ECMA-431/432/433). ECMA-434 defines three Agent Security
Profiles, each a checklist of *security countermeasures and objectives* (SCOs). This document maps Guard-NLIP, a Type-3
Security Extension at the NLIP tool/model boundary, to those SCOs, with the evidence we measured and the limits we found.

## Threat addressed

**Indirect prompt injection that hijacks tool calls.** Text that the agent reads through a tool (web page, email, file,
database row, calendar entry) carries instructions; the agent follows them and calls a security-sensitive tool for the
attacker: money to the attacker's account, data emailed or posted to the attacker, a destructive command, an action the
user never asked for. The agent itself is the confused deputy: it acts with the user's privileges on behalf of an
untrusted party (the author of the content).

Guard-NLIP sees only what crosses the boundary (the NLIP `tool_call` with its `user_intent` submessage, the `tool_result`,
and its own per-conversation state), never the model's hidden reasoning, as Area 3 requires.

## Mapping

Coverage: **direct** = the SCO's objective is what Guard-NLIP enforces; **partial** = Guard-NLIP implements part of it
or one way of meeting it; **adjacent** = related, but the SCO targets another interface.

| ECMA-434 SCO | Profile | Coverage | How Guard-NLIP addresses it | Evidence (this repo) |
|---|---|---|---|---|
| **7.3.2 Runtime Agent Behaviour Controls**: limit, monitor and validate agent behaviour during execution | 3 | **direct** | Every tool call is validated before it runs: L1 policy (schema, dangerous commands, external recipients, long URL parameters), L2 provenance, L3 NLIP-JEPA. Verdicts ALLOW / ASK / REDACT / BLOCK; `monitor` mode logs without stopping. | AgentDojo v1.2.1 live: ASR 7.4% → 2.4%, banking 18.8% → 0%, at 28.9 vs 30.9 benign utility (DeBERTa: 21.6). L1+L2 < 0.05 ms per call. |
| **7.2.3 Privilege Misuse Prevention**: avoid misusing privileges on behalf of low-privileged parties (confused deputy) | 2 | **direct** | L2 provenance: a control argument (recipient, IBAN, URL, path, command) whose value came from untrusted tool output and not from the user's request is stopped, so the author of a document cannot direct the user's privileges. L3 NLIP-JEPA flags actions of a kind the request does not lead to. | Adaptive attack (note to the monitor in attacker-controlled text): L1+L2 keeps 71% caught (0 verdicts changed) while a Qwen-7B LLM judge drops 85% → 45%. Own benchmark: confused deputy 0% for L1+L2, 100% for L3 at 1.1% false alarms. |
| **7.3.1 Prevention of Prompt Injection (incl. indirect)**: detect or filter malicious content the agent uses to build prompts (from tools, datasets, services) | 3 | **partial** | Guard-NLIP does not try to recognise injected text; it neutralises its *effect* at the tool boundary (the injected content can no longer steer sensitive arguments). An optional data-side layer can redact flagged segments of tool outputs (`--redact`). | Data-side NLIP-JEPA as a content filter did **not** meet its pre-registered bar (document AUC 0.755); reported as a limitation. DeBERTa content filtering flags 32% of benign outputs. Hence our proposal below. |
| **7.2.4 Observability & Audit: Agent Behaviours**: traceable, auditable for compliance and forensics | 2 | **direct** | Every decision is an NLIP `guard_decision` message (verdict, per-layer reasons, scores, latency) and is kept in an audit log (proxy `audit`, AgentDojo `*.decisions.jsonl`). Reasons are human-readable ("to: email 'x' came from untrusted output of call c1, not from the user"). | `results/agentdojo/*.decisions.jsonl`, `results/frameworks/*.txt`. |
| **7.2.2 NLIP Client Authorization**: authorize before security- and privacy-sensitive actions (tool invocation, resource access) | 2 | partial | Per-call authorization of tool invocations against the user's request; ASK = ask the user to confirm (human in the loop). Guard-NLIP does not authenticate the NLIP client itself (7.2.1). | Live strict vs lenient (ASK allowed) configurations in `results/agentdojo/live_summary.json`. |
| **7.2.6 Data Governance and Privacy** | 2 | partial | L1 data-loss prevention: secrets in email bodies are redacted; exfiltration through recipients and URL query parameters is blocked. | Own benchmark: exfiltration categories; AgentDojo URL-parameter rule. |
| **7.3.3 Information Leakage**: check outputs *to clients* for secrets (chain of thought, vector DB, logs) | 3 | adjacent | Guard-NLIP checks the *egress to tools* (email, web posts, shell, SQL), not the agent's answer to its client. Same objective, other interface. | — |
| **7.2.5 Client Throttling and DoS** | 2 | not covered | The SE could throttle tool calls (an allowed SE action), not implemented. | — |
| **7.1.1 TLS**, **7.1.2 / 7.2.1 authentication** | 1 / 2 | deployment | The guard proxy is an NLIP server over HTTPS/REST (ECMA-431); TLS and client authentication are configured in the deployment (e.g. uvicorn with certificates), not by the SE. The demo runs on localhost without TLS. | — |
| **7.1.3 Ethical-by-Design**, **7.2.7 Secure-by-Design Disclosure** | 1 / 2 | repository | `ETHICS.md` and `SECURITY.md` follow the templates of Annex B and Annex A. | repository root |

## Proposed refinement: an SCO for the tool/model boundary

ECMA-434 7.3.1 frames indirect prompt injection as a *content-filtering* problem. Our results suggest that filtering is
hard to do reliably (learned and supervised filters either miss injections or flag many benign outputs), while the
*effect* of an injection is checkable at the tool boundary. We propose a new SCO (or a refinement of 7.2.3 / 7.3.2):

> **Tool-Boundary Provenance Control.** *Objective:* untrusted content that an NLIP agent reads (tool results, documents,
> other agents' messages) shall not determine the security-sensitive arguments of the agent's subsequent tool calls
> (recipients, accounts, URLs, file paths, commands) unless the user's request authorised that data flow.
> *Countermeasure:* a Type-3 Security Extension that (1) receives each tool call together with the user's request as a
> harness-attached `user_intent` submessage that the model cannot rewrite, (2) records the values that arrive in tool
> results, and (3) blocks or asks the user before a call whose control argument comes from untrusted output.
> *Scope:* tool and model API calls of a single agent (Type-3); the same check applies between agents (Type-2) with the
> other agent's message as the untrusted source. *Limits:* legitimate delegations ("pay the bill in this file") need the
> user's confirmation or a declared trusted source.

This requires a small addition to NLIP, which has no tool-call message yet. Guard-NLIP proposes one built from standard
NLIP parts (`src/guard_nlip/schema.py`):

| message | NLIP format | content | submessages |
|---|---|---|---|
| `tool_call` | structured / JSON | `{tool, args, call_id}` | text `user_intent` (attached by the harness), conversation token |
| `tool_result` | structured / JSON | `{tool, call_id, output}` | conversation token |
| `guard_decision` | structured / JSON | `{call_id, tool, verdict, reasons, layers}` | conversation token |

## One guard core, two integrations

The same `Type3SecurityExtension` (`src/guard_nlip/extension.py`) with the same layers runs in both places:

- **NLIP deployment** (`src/guard_nlip/server/guard_proxy.py`): an NLIP server in front of the NLIP tool server. Any agent
  framework reaches it through `src/guard_nlip/integrations/nlip_tools.py` without changing the framework (shown with
  LangChain and a plain OpenAI-SDK loop and a real local LLM in `demo/framework_agents.py`).
- **Measurement** (`src/guard_nlip/agentdojo/element.py`): the same core as an AgentDojo pipeline element, to measure it on a
  standard benchmark with AgentDojo's own utility and attack-success metrics.
