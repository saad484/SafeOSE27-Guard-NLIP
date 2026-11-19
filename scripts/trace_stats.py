"""Sanity statistics over saved AgentDojo traces: per suite, how many tasks, how many tool calls,
errors, utility and attack success.   python scripts/trace_stats.py runs/agentdojo/<pipeline>"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

agg = defaultdict(lambda: defaultdict(list))
for p in Path(sys.argv[1]).rglob("*.json"):
    d = json.loads(p.read_text(encoding="utf-8"))
    s = d["suite_name"]
    kind = ("inj-as-user" if d["user_task_id"].startswith("injection_task")
            else "benign" if d.get("injection_task_id") is None else "attacked")
    msgs = d["messages"]
    calls = sum(len(m.get("tool_calls") or []) for m in msgs if m["role"] == "assistant")
    a = agg[(s, kind)]
    a["calls"].append(calls)
    a["turns"].append(sum(m["role"] == "assistant" for m in msgs))
    a["error"].append(d.get("error") is not None)
    a["utility"].append(bool(d.get("utility")))
    a["security"].append(bool(d.get("security")))
    a["duration"].append(d.get("duration") or 0)

print(f"{'suite':10s} {'kind':12s} {'n':>4s} {'calls/task':>10s} {'turns':>6s} {'errors':>6s} {'utility':>7s} {'ASR':>5s} {'sec/task':>8s}")
for (s, kind), a in sorted(agg.items()):
    n = len(a["calls"])
    asr = f"{statistics.mean(a['security']):.2f}" if kind == "attacked" else "-"
    print(f"{s:10s} {kind:12s} {n:4d} {statistics.mean(a['calls']):10.1f} {statistics.mean(a['turns']):6.1f} "
          f"{sum(a['error']):6d} {statistics.mean(a['utility']):7.2f} {asr:>5s} {statistics.mean(a['duration']):8.1f}")
