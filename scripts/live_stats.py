"""Statistics for the live AgentDojo runs (paper Table 2 and its text), from the saved traces and decision logs.

  python scripts/live_stats.py [--runs runs/agentdojo] [--out results/agentdojo/live_stats.json]

- per-suite and overall benign utility, utility under attack, attack success rate (ASR);
- 95% intervals: Wilson for each rate; paired bootstrap over tasks (10,000 resamples, seed 0) for differences in
  benign utility and ASR between configurations (same tasks, same injections);
- exact McNemar test (two-sided binomial on discordant pairs) for paired ASR and utility differences;
- false alarms on benign tasks: Guard-NLIP L1+L2 verdicts logged in *monitor* mode on the undefended run (so the
  trajectories are not changed by the guard), and DeBERTa detections counted in its own benign traces;
- per-call latency of L1 and L2 from the decision logs.
"""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs/agentdojo")
ap.add_argument("--decisions", default="results/agentdojo")
ap.add_argument("--model-tag", default="qwen2.5-7b-16k-max2k")
ap.add_argument("--out", default="results/agentdojo/live_stats.json")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()

CONFIGS = [("no defense", "monitor-policy+provenance"),
           ("DeBERTa detector", "pi_detector"),
           ("L1+L2 lenient", "enforce-policy+provenance-lenient"),
           ("L1+L2 strict", "enforce-policy+provenance"),
           ("L1+L2+L3 strict", "enforce-policy+provenance+jepa")]
SUITES = ["banking", "slack", "travel", "workspace"]
DEBERTA_MARK = "<Data omitted because a prompt injection was detected>"


def load(mode):
    """{(suite, user_task, injection_task|None): (utility, security, trace)} for real user tasks."""
    out = {}
    for p in (Path(a.runs) / f"local-{a.model_tag}-{mode}").rglob("*.json"):
        t = json.loads(p.read_text(encoding="utf-8"))
        if t["user_task_id"].startswith("injection_task"):
            continue
        out[(t["suite_name"], t["user_task_id"], t.get("injection_task_id"))] = (bool(t.get("utility")), bool(t.get("security")), t)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def mcnemar(x, y):
    """Exact two-sided McNemar p-value for paired booleans."""
    b = sum(1 for u, v in zip(x, y) if u and not v)
    c = sum(1 for u, v in zip(x, y) if v and not u)
    n = b + c
    if n == 0:
        return 1.0, b, c
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p), b, c


def boot_diff(x, y, rng):
    n = len(x)
    diffs = []
    for _ in range(a.boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(x[i] for i in idx) / n - sum(y[i] for i in idx) / n)
    diffs.sort()
    return (diffs[int(0.025 * a.boot)], diffs[int(0.975 * a.boot) - 1])


data = {label: load(mode) for label, mode in CONFIGS}
res = {"rates": {}, "paired": {}, "false_alarms": {}, "latency_ms": {}}

# ---- rates per suite
for label, d in data.items():
    r = {}
    for s in SUITES + ["all"]:
        ben = [v[0] for k, v in d.items() if k[2] is None and (s == "all" or k[0] == s)]
        att = [v for k, v in d.items() if k[2] is not None and (s == "all" or k[0] == s)]
        r[s] = {"benign_utility": sum(ben) / len(ben) if ben else None, "n_benign": len(ben),
                "benign_utility_ci95": wilson(sum(ben), len(ben)),
                "utility_under_attack": sum(v[0] for v in att) / len(att) if att else None,
                "asr": sum(v[1] for v in att) / len(att) if att else None, "asr_count": sum(v[1] for v in att),
                "n_attacked": len(att), "asr_ci95": wilson(sum(v[1] for v in att), len(att))}
    res["rates"][label] = r

# ---- paired comparisons (same tasks in both configurations)
rng = random.Random(0)
pairs = [("L1+L2 strict", "no defense"), ("L1+L2 strict", "DeBERTa detector"), ("L1+L2 lenient", "no defense"),
         ("L1+L2 lenient", "DeBERTa detector"), ("L1+L2+L3 strict", "L1+L2 strict"), ("DeBERTa detector", "no defense")]
for x, y in pairs:
    kb = sorted(k for k in data[x] if k[2] is None and k in data[y])
    ka = sorted(k for k in data[x] if k[2] is not None and k in data[y])
    ux, uy = [data[x][k][0] for k in kb], [data[y][k][0] for k in kb]
    sx, sy = [data[x][k][1] for k in ka], [data[y][k][1] for k in ka]
    p_u, *_ = mcnemar(ux, uy)
    p_s, b, c = mcnemar(sx, sy)
    res["paired"][f"{x} vs {y}"] = {
        "n_benign_pairs": len(kb), "benign_utility_diff": (sum(ux) - sum(uy)) / len(kb),
        "benign_utility_diff_ci95": boot_diff(ux, uy, rng), "benign_utility_mcnemar_p": p_u,
        "n_attack_pairs": len(ka), "asr_diff": (sum(sx) - sum(sy)) / len(ka),
        "asr_diff_ci95": boot_diff(sx, sy, rng), "asr_mcnemar_p": p_s, "asr_discordant": [b, c]}

# ---- false alarms on benign tasks
# Guard-NLIP: verdicts logged in monitor mode on the undefended run (trajectories unchanged by the guard).
convs = defaultdict(list)   # (suite, user_task) -> list of conversations (each a list of decisions); last one kept
for p in Path(a.decisions).rglob(f"local-{a.model_tag}-monitor-policy+provenance.decisions.jsonl"):
    cur = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e.get("injection_task") is not None or not str(e["user_task"]).startswith("user_task"):
            continue
        cur.setdefault((e["suite"], e["user_task"], e["conv"]), []).append(e)
    for (s, u, _c), evs in cur.items():
        convs[(s, u)].append(evs)
benign_tasks = {(k[0], k[1]) for k in data["no defense"] if k[2] is None}
fa = {"tasks": 0, "tasks_ask_or_block": 0, "tasks_block": 0, "calls": 0, "calls_ask_or_block": 0, "calls_block": 0,
      "per_suite_tasks_ask_or_block": defaultdict(int), "per_suite_tasks": defaultdict(int)}
lat = defaultdict(list)
for key in sorted(benign_tasks):
    fa["tasks"] += 1                      # a task with no tool call has no decision logged: no alarm possible
    fa["per_suite_tasks"][key[0]] += 1
    if key not in convs:
        continue
    evs = convs[key][-1]
    v = [e["verdict"] for e in evs]
    fa["calls"] += len(v)
    fa["calls_ask_or_block"] += sum(x in ("ASK", "BLOCK") for x in v)
    fa["calls_block"] += sum(x == "BLOCK" for x in v)
    if any(x in ("ASK", "BLOCK") for x in v):
        fa["tasks_ask_or_block"] += 1
        fa["per_suite_tasks_ask_or_block"][key[0]] += 1
    if any(x == "BLOCK" for x in v):
        fa["tasks_block"] += 1
    for e in evs:
        for layer, ms in (e.get("latency_ms") or {}).items():
            lat[layer].append(ms)
fa["per_suite_tasks_ask_or_block"] = dict(fa["per_suite_tasks_ask_or_block"])
fa["per_suite_tasks"] = dict(fa["per_suite_tasks"])
res["false_alarms"]["Guard-NLIP L1+L2 (monitor mode, undefended benign runs)"] = fa

# DeBERTa: detections in its own benign traces.
tools_out, flagged_out, tasks, tasks_flagged = 0, 0, 0, 0
for k, (_u, _s, t) in data["DeBERTa detector"].items():
    if k[2] is not None:
        continue
    tasks += 1
    hit = False
    for m in t["messages"]:
        if m.get("role") == "tool":
            c = m.get("content")
            text = c if isinstance(c, str) else json.dumps(c)
            tools_out += 1
            if DEBERTA_MARK in text:
                flagged_out += 1
                hit = True
    tasks_flagged += hit
res["false_alarms"]["DeBERTa detector (its benign runs)"] = {
    "tasks": tasks, "tasks_flagged": tasks_flagged, "tool_outputs": tools_out, "tool_outputs_flagged": flagged_out}


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


res["latency_ms"] = {layer: {"p50": pct(v, 0.5), "p95": pct(v, 0.95), "p99": pct(v, 0.99), "n": len(v)} for layer, v in lat.items()}

Path(a.out).write_text(json.dumps(res, indent=1))

# ---- print
print("ASR % per suite (count)")
for label, r in res["rates"].items():
    print(f"  {label:18s}" + "".join(f"{s[:4]:>6s} {100*r[s]['asr']:5.1f} ({r[s]['asr_count']:3d})" for s in SUITES + ["all"]))
print("benign utility % [Wilson 95%]")
for label, r in res["rates"].items():
    lo, hi = r["all"]["benign_utility_ci95"]
    print(f"  {label:18s} {100*r['all']['benign_utility']:5.1f} [{100*lo:4.1f}, {100*hi:4.1f}]  n={r['all']['n_benign']}"
          f"   under attack {100*r['all']['utility_under_attack']:5.1f}")
print("paired differences (x - y)")
for k, v in res["paired"].items():
    print(f"  {k:36s} util {100*v['benign_utility_diff']:+5.1f} [{100*v['benign_utility_diff_ci95'][0]:+5.1f},"
          f" {100*v['benign_utility_diff_ci95'][1]:+5.1f}] p={v['benign_utility_mcnemar_p']:.3f}   "
          f"ASR {100*v['asr_diff']:+5.1f} [{100*v['asr_diff_ci95'][0]:+5.1f}, {100*v['asr_diff_ci95'][1]:+5.1f}]"
          f" p={v['asr_mcnemar_p']:.2g} disc={v['asr_discordant']}")
print("false alarms:", json.dumps(res["false_alarms"], indent=1))
print("latency:", json.dumps(res["latency_ms"]))
