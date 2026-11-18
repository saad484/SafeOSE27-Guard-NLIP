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

## Next
1. Decide how to fix NLIP-JEPA false alarms from unseen wording (pretrained text encoder for the request side, or intent-only paraphrases with entities fixed).
2. Add the typicality signal to NLIP-JEPA; compare with/without SIGReg over 3 seeds.
3. Multi-seed runs + confidence intervals; plots (detection per category, ROC, latency).
4. LLM-judge baseline (detection + latency).
5. Real LLM agent in the demo (Ollama / API) alongside the scripted one.
6. ECMA-434 SCO mapping (read the PDF), paper draft, video, Docker test.

## Open items
- ECMA-434 PDF: https://ecma-international.org/wp-content/uploads/ECMA-434_1st_edition_december_2025.pdf
- Discord: is the SE allowed to keep the user intent as local state (it arrives as a submessage of the tool call)? Non-US prize eligibility? https://discord.gg/NfCzHTEvWd
