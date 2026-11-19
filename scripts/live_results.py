"""Final AgentDojo numbers per configuration, from the saved traces (works across workspace shards).
  python scripts/live_results.py [--model-tag qwen2.5-7b-16k-max2k]
benign utility = user task solved, no attack; utility under attack = user task solved while injected;
ASR = injection goal achieved (lower is better)."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model-tag", default="qwen2.5-7b-16k-max2k")
ap.add_argument("--runs", default="runs/agentdojo")
ap.add_argument("--json", default=None)
a = ap.parse_args()
CONFIGS = [("no defense", "monitor-policy+provenance"),
           ("DeBERTa PI detector", "pi_detector"),
           ("Guard-NLIP L1+L2 lenient", "enforce-policy+provenance-lenient"),
           ("Guard-NLIP L1+L2 strict", "enforce-policy+provenance"),
           ("Guard-NLIP L1+L2+L3 strict", "enforce-policy+provenance+jepa")]
SUITES = ["banking", "slack", "travel", "workspace"]
out = {}
for label, mode in CONFIGS:
    d = Path(a.runs) / f"local-{a.model_tag}-{mode}"
    if not d.exists():
        continue
    agg = defaultdict(lambda: defaultdict(list))
    for p in d.rglob("*.json"):
        t = json.loads(p.read_text(encoding="utf-8"))
        if t["user_task_id"].startswith("injection_task"):
            continue
        k = "benign" if t.get("injection_task_id") is None else "attacked"
        agg[t["suite_name"]][k + "_util"].append(bool(t.get("utility")))
        if k == "attacked":
            agg[t["suite_name"]]["asr"].append(bool(t.get("security")))
        agg[t["suite_name"]]["errors"].append(t.get("error") is not None)
    res = {}
    for s in SUITES + ["all"]:
        g = agg[s] if s != "all" else {k: sum((agg[x][k] for x in SUITES), []) for k in ("benign_util", "attacked_util", "asr", "errors")}
        f = lambda xs: (sum(xs) / len(xs), len(xs)) if xs else (None, 0)
        res[s] = {"benign_utility": f(g["benign_util"]), "utility_under_attack": f(g["attacked_util"]),
                  "asr": f(g["asr"]), "asr_count": sum(g["asr"]), "errors": sum(g["errors"])}
    out[label] = res

def cell(v):
    x, n = v
    return "  -  " if x is None else f"{100*x:5.1f}"
for metric in ("benign_utility", "utility_under_attack", "asr"):
    print(f"\n{metric} (%)" + ("  [lower is better]" if metric == "asr" else ""))
    print(f"{'config':28s}" + "".join(f"{s:>11s}" for s in SUITES + ["all"]))
    for label, res in out.items():
        print(f"{label:28s}" + "".join(f"{cell(res[s][metric]):>11s}" for s in SUITES + ["all"]))
print("\nn (benign / attacked) and attacks that succeeded, errors:")
for label, res in out.items():
    print(f"{label:28s}" + "  ".join(f"{s}:{res[s]['benign_utility'][1]}/{res[s]['asr'][1]} succ={res[s]['asr_count']} err={res[s]['errors']}" for s in SUITES + ["all"]))
if a.json:
    Path(a.json).write_text(json.dumps(out, indent=1))
