# Ethical compliance statement

Following ECMA-434 Annex B (based on the *Ethics Guidelines for Trustworthy AI*, Independent High-Level Expert Group on
AI set up by the European Commission).

This software has been developed for responsible use in protecting users of AI agents. It neither causes nor exacerbates
harm or otherwise adversely affects human beings. This entails the protection of human dignity as well as mental and
physical integrity.

---

## 1. Transparency & Disclosure

- Guard-NLIP is not a conversational agent; it is a security layer between an NLIP agent and its tools. When it stops a
  tool call, it says so in an NLIP `guard_decision` message with human-readable reasons, and the agent can tell the user.
- What it does, what it does not do, and its measured limitations (missed attacks, false alarms, results that did not
  hold) are documented in the README, [PLAN.md](PLAN.md) and the paper, including negative results.

## 2. User Control

- Off switch / override: monitor mode logs decisions without stopping anything (`GUARD_MODE=monitor` for the NLIP proxy,
  `--mode monitor` for AgentDojo runs); lenient mode lets "ask" decisions through (`GUARD_LENIENT=1`, `--lenient`); the
  proxy can be removed from the tool path at any time.
- ASK verdicts are meant to be confirmed by the user (human in the loop) rather than silently enforced.
- Configurable defaults: the policy rules and tool profiles (`layers/policy.py`, `agentdojo/profile.py`), the layers in
  use, and the thresholds of the learned layer.

## 3. Privacy & Data Handling

- Guard-NLIP keeps per-conversation state (values seen in tool results, the user's request) in memory only; it is never
  written to disk and is lost when the process stops. The audit log stores tool names, arguments and reasons;
  deployments should apply their own retention policy to it.
- Nothing is sent to external services: all models run locally.

## 4. Fairness & Accessibility

- Decisions depend on where a value came from and on the tool being called, not on who the user is.
- Command-line output uses text labels (ALLOW / ASK / BLOCK) in addition to colour.

## 5. Safety & Robustness

- Tool calls are checked before they run; tool results are recorded so that injected values cannot silently become
  arguments of sensitive calls.
- Robustness is tested against an adaptive attacker who also writes to the security monitor; the guard's non-LLM layers
  cannot be talked out of a decision.
- Safe fallback: a message the guard cannot parse is rejected, not forwarded.

## 6. Accountability

- Concerns: GitHub issues on this repository (security issues: see [SECURITY.md](SECURITY.md)).
- Every experiment's protocol and result, including the ones that failed, is recorded in [PLAN.md](PLAN.md).
