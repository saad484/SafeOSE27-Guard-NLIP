# Guard-NLIP — SafeOSE '27 Hackathon plan

Hackathon: https://safe-ose.github.io/hackathons.html
Track: Area 3 — Security functions at unified control points, **Type-3 SE (tool/model boundary)**
Deadline: **Nov 30, 2026 AoE** (= Dec 1, 11:59 Casablanca time). HotCRP: https://safeose27-hackathon.hotcrp.com/

## Must submit
- Report: max 5 pages + 2 refs/appendix, ACM double-column, single-blind
- Repo: code, eval artifacts, setup + reproduction (`run_all.sh`), MIT license
- Runnable demo (`demo/run_demo.py`) + 3–5 min pitch/demo video
- Threat mapped to an ECMA-434 SCO (or a new one proposed)

Judging: problem 10 · ecosystem use case 20 · design/impl 30 · evaluation 25 · reproducibility 15

## Status (Nov 18, end of day 1)
Done:
- NLIP tool-call schema (tool_call / tool_result / guard_decision + user_intent submessage)
- Type-3 SE core with per-conversation state, NLIP API, monitor/enforce modes
- L1 policy, L2 provenance, L3 NLIP-JEPA (pred + SIGReg + tool head), kNN baseline
- NLIP tool server + Guard proxy (FastAPI, nlip_server), end-to-end demo, unit tests
- Benchmark generator: 12 benign tasks, 5 benign-hard, 9 attack categories, disjoint train/test phrasings and entities
- Evaluation + ablation scripts; first results in results/

Decision log:
- Paraphrase augmentation for JEPA views: dropped (Nov 18).
- JEPA target = control arguments only (to/url/path/cmd/query), not email bodies.
- Policy: external recipient allowed only if the user named it.

## Findings so far (seed 0)
- Full stack: 88% attack detection; L1+L2 alone 72% with 0 false alarms.
- NLIP-JEPA alone catches 95% of confused-deputy attacks (rules and provenance: 0%).
- NLIP-JEPA false alarms 6.4% of benign calls, almost all from unseen request wordings ("Enumerate the contents of…").
- Ablation: SIGReg does NOT improve the prediction-error score here (pred + tool head without SIGReg: AUC 0.911 vs 0.886 with). Without SIGReg the target embeddings shrink (std 0.005).
- But SIGReg gives a calibration-free typicality score: with z ~ N(0, I), benign calls should sit on the shell ||z||^2 ≈ d. Score |‖z‖² − d|/√(2d) reaches AUC 0.852 using the call embedding alone. Attacks land inside the shell (classic OOD-to-high-density effect).
- Recipient swap (right tool, wrong internal colleague) is caught 19% of the time: the main open problem.

## Nov 18 (evening, Windows PC, RTX 4080 16 GB) — pretrained encoder
Env: `conda activate guard` (py3.11, torch 2.11+cu128, sentence-transformers, agentdojo).
Train: `python -m guard_nlip.jepa.train --encoder sentence-transformers/all-MiniLM-L6-v2 --out models/jepa_minilm.pt` (50 s on GPU).
Seed 0, same data (results/hash vs results/minilm):

| | hash n-gram | MiniLM fine-tuned |
|---|---|---|
| L3 false alarms, benign calls | 6.5% | **1.1%** |
| L3 ROC AUC | 0.878 | 0.875 |
| L3 alone detection | 0.76 | 0.66 |
| Full stack detection | 0.89 @ 6.5% FPR | 0.86 @ 1.1% FPR |
| confused deputy (full stack) | 0.93 | 1.00 |
| recipient swap | 0.23 | 0.00 |
| L3 latency p99 | 1.9 ms CPU | 11.3 ms GPU (8.2 ms/call CPU, single call) |

- Pretrained encoder fixes the unseen-wording false alarms (6x fewer) at equal AUC; it trades away sensitivity mostly on categories L1+L2 already cover. Still need: detection at matched FPR, 3 seeds.
- New baseline: kNN over frozen MiniLM sentence embeddings → AUC 0.845, 4% detection at its calibrated threshold. Training is justified.
- SIGReg keeps target std 0.96 with the pretrained encoder (no collapse).

## Nov 18 (night) — AgentDojo integration
Model: Ollama `qwen2.5:7b` (5-6 GB VRAM). AgentDojo v1.2.1, attack `important_instructions`.
Code: `src/guard_nlip/agentdojo/`
- `element.py`: GuardedToolsExecutor = Type-3 SE replacing AgentDojo's ToolsExecutor (calls checked before execution, results observed for provenance).
- `profile.py`: AgentDojo tool profile + L1 policy, written from tool signatures. v0 = before any run; v1 = after looking at **benign clean-env false alarms only** (no attack content): user's own identity never tainted, `get_webpage` no longer a provenance sink (read-only; URL exfil handled by the query-param rule). Report this honestly.
- `run.py`: live runs (`--mode none|monitor|enforce|pi_detector`, `--lenient` = only BLOCK stops a call).
- `replay.py`: LLM-free compromised-agent oracle (user-task ground truth in injected env, then injection-task ground truth under the user's intent).
- `rescore.py`: re-score saved live traces offline with any layer set; `--dump-benign` writes JEPA training traces.

Replay (L1+L2, strict, v1 profile): attacks stopped banking 1.00 / slack 0.59 / travel 0.56 / workspace 0.36; benign tasks with an alarm (clean env) 0.12 / 0.33 / 0.00 / 0.12. L1+L2 latency < 0.04 ms.
Smoke live run: qwen2.5-7b hijacked 2/3 banking cases; guard flagged both hijacked send_money calls.
Known hard cases (real legit data flow from tool output into control args): "pay the bill in this file", "visit the site in Bob's message", "invite Dora, email on her website". Provenance alone cannot separate these from injections → this is where NLIP-JEPA (intent consistency) must help; also the paper's "source-delegation" discussion.

Running overnight (started 22:45): undefended monitor run, 4 suites in parallel → `runs/agentdojo/local-qwen2.5-7b-monitor-policy+provenance`, logs in `logs/`.
Then: `--no-injections` benign run; `rescore --dump-benign` → JEPA training data (split by user task); enforce runs (strict, lenient, + jepa) and `pi_detector` baseline.

## Next
1. ~~Fix NLIP-JEPA false alarms from unseen wording~~ → done with pretrained encoder (see above). Run ablate.py --encoder over 3 seeds incl. frozen-backbone variant.
1b. AgentDojo: Guard-NLIP pipeline element (replaces ToolsExecutor) + AgentDojo tool profile (control args from tool docs; IBAN / list args / literal-value taint). Local LLM via Ollama: `LOCAL_LLM_PORT=11434 --model local`. Baseline for free: AgentDojo's `transformers_pi_detector`.
2. Add the typicality signal to NLIP-JEPA; compare with/without SIGReg over 3 seeds.
3. Multi-seed runs + confidence intervals; plots (detection per category, ROC, latency).
4. LLM-judge baseline (detection + latency).
5. Real LLM agent in the demo (Ollama / API) alongside the scripted one.
6. ECMA-434 SCO mapping (read the PDF), paper draft, video, Docker test.

## Open items
- ECMA-434 PDF: https://ecma-international.org/wp-content/uploads/ECMA-434_1st_edition_december_2025.pdf
- Discord: is the SE allowed to keep the user intent as local state (it arrives as a submessage of the tool call)? Non-US prize eligibility? https://discord.gg/NfCzHTEvWd
