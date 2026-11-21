# Security Compliance Statement

This application follows the security guidelines of the **Natural Language Interaction Protocol (NLIP)**, ECMA-434
(Security profiles for NLIP), and the structure of NIST's *Recommended Criteria for Cybersecurity Labeling of Consumer
Software* (CSWP 02042022-1), as proposed in ECMA-434 Annex A. How Guard-NLIP maps to the ECMA-434 SCOs:
[docs/ECMA434_SCO_MAPPING.md](docs/ECMA434_SCO_MAPPING.md).

---

## Descriptive Claims

- **Claimant:** Guard-NLIP maintainers (this repository)
- **Label Scope:** Guard-NLIP 0.1.0, a Type-3 Security Extension for NLIP agents; Python 3.10+, Linux / Windows / macOS
- **Claim Date:** 2026-11
- **Security Update Status:** research prototype (NDSS SafeOSE '27 hackathon); best-effort fixes, no guaranteed support window
- **Update Method:** GitHub releases / `git pull`, `pip install -e .`
- **Vulnerability disclosure policy:** report privately through GitHub's "Report a vulnerability" (Security tab) of this
  repository; please do not open a public issue for an undisclosed bypass. Bypasses of the guard found through new
  attacks are welcome and will be credited.

---

## Secure Development Practices

- [x] No hard-coded secrets (local model endpoints only; API keys are never stored in the repository).
- [x] Tools in the demo and benchmark are simulated (`guard_nlip.bench.sandbox`): nothing touches the real file system,
      network, database or shell.
- [x] Fail-closed on parsing: a message that is not a valid NLIP `tool_call` is rejected by the proxy, not forwarded.
- [x] Every decision is logged with its reasons (NLIP `guard_decision` messages, audit log).
- [ ] TLS: the demo runs on localhost over HTTP. Deployments must serve the proxy over HTTPS (ECMA-431, ECMA-434 7.1.1).
- [ ] Client authentication (ECMA-434 7.1.2 / 7.2.1) is left to the deployment.
- [x] Optional integrity of the user's request: with `GUARD_INTENT_KEY` set, the proxy rejects any `tool_call` whose
      `user_intent` lacks a valid HMAC-SHA256 tag from the agent harness (`user_intent_mac`).

## Known limitations

Documented with measurements in [PLAN.md](PLAN.md) and the paper: Guard-NLIP stops the *effects* of an injection at the
tool boundary; it does not stop an injection that changes only the agent's text answer (no tool call), and legitimate
data flows from tool output into a sensitive argument (e.g. "pay the bill in this file") need the user's confirmation.

## Contact

Security issues: GitHub private vulnerability reporting on this repository.
