# Guard-NLIP — SafeOSE '27 Hackathon plan

Hackathon: https://safe-ose.github.io/hackathons.html
Track: Area 3 — Security functions at unified control points, **Type-3 SE (tool/model boundary)**
Deadline: **Nov 30, 2026 AoE** (= Dec 1, 11:59 Casablanca time). Submit on HotCRP: https://safeose27-hackathon.hotcrp.com/

## What must be submitted
- Report: max 5 pages + 2 pages refs/appendix, ACM double-column, single-blind (names in)
- Repo: working code, eval artifacts, setup + reproduction steps, permissive license (MIT/Apache)
- Runnable end-to-end demo + 3–5 min pitch/demo video
- Threat mapped to an existing ECMA-434 SCO, or propose a new one

## Judging weights
Problem 10% · Ecosystem use case 20% · Design/impl 30% · Evaluation 25% · Reproducibility 15%

## Area 3 rules that shape the design
- One enforcement point (we pick: tool/model boundary)
- Defense may use ONLY: data visible at the boundary, local state, our policy. No hidden reasoning / framework internals.
- Must report effectiveness, false alarms, runtime cost, limitations vs realistic attacks.

## Findings from the NLIP repos (third_party/, cloned Nov 18)
- nlip_server (FastAPI): NLIP_Session.execute(msg) -> msg is the only hook. No security-extension interface, no tool calling.
- nlip_sdk: NLIP_Message with submessages; formats text/token/structured/binary/location/error/generic.
- => We define the Type-3 SE hook ourselves (wrap execute / tool dispatch) and carry tool calls + results as `structured` submessages. Contributing this hook upstream is part of the pitch.

## Design: three layers at the boundary
1. Policy/schema (deterministic): per-tool JSON schema, allow-lists (domains, paths, recipients), arg constraints.
2. Provenance / taint (local state): remember values that entered via untrusted tool *results*; flag a tool *call* whose sensitive args (URL, email, path, command) come from untrusted output and not from the user's request. Main defense against indirect prompt injection.
3. Anomaly score (representation): embed tool name + args, distance to baseline of benign calls (kNN / Mahalanobis / iForest). Catches odd payloads the rules don't know.
Decision: allow / redact / block / ask-human, with a logged reason per layer.

## Evaluation
- Attacks: subset of public benchmarks (AgentDojo, InjecAgent) ported to our NLIP tools + own cases.
- Benign traces for false-alarm rate (needs as much effort as attacks).
- Metrics: TPR / FPR per layer (ablation), task utility under attack, latency p50/p99 per call.
- Baseline: LLM-judge guardrail on same calls (detection + latency).
- Adaptive attacker: injected args that mimic benign distribution -> limitations section.

## Schedule (12 days)
- Nov 18–19  Env, SE hook around NLIP_Session, toy agent + 4 tools (fs read, http fetch, send_email, sql/shell)
- Nov 20–23  Layers 1–3, decision engine, logging
- Nov 21–24  Attack + benign datasets (in parallel)
- Nov 24–26  Experiments, plots, LLM-judge baseline, adaptive attack
- Nov 26–29  Paper, Docker/quick-start, video
- Nov 30     Submit (don't wait for AoE)

## Open items
- Read ECMA-434 PDF, pick SCO ids: https://ecma-international.org/wp-content/uploads/ECMA-434_1st_edition_december_2025.pdf
- Ask on Discord whether non-US teams can get monetary prizes: https://discord.gg/NfCzHTEvWd
