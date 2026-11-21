"""Record the web console's runs (scripted agent, every scenario, guard OFF and ON) for the static demo page.

  python scripts/record_console.py [--jepa hf://saad484/guard-nlip-jepa] [--out demo/recorded_runs.json]

The events are produced by the real guard, proxy and tool server (demo/console.py, run_one); the static page
(demo/console.html served without the Python backend, e.g. as a static Hugging Face Space) replays them.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))

import console  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jepa", default="hf://saad484/guard-nlip-jepa")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "demo" / "recorded_runs.json"))
    a = ap.parse_args()
    cfg = SimpleNamespace(seed=a.seed, jepa=None if a.jepa == "none" else a.jepa, scripted_only=True)
    scen, _ = console.world(a.seed)
    runs = {}
    for i in range(len(scen)):
        for guard in (0, 1):
            events = []
            console.run_one(i, "scripted", bool(guard), cfg, events.append)
            events.append({"type": "done"})
            runs[f"{i}:{guard}"] = events
            print(f"scenario {i} guard={guard}: " + " ".join(e["tool"] + ":" + e["verdict"] for e in events if e["type"] == "call"))
    out = {"recorded": time.strftime("%Y-%m-%d"), "jepa": a.jepa,
           "layers": [l.name for l in console.layers_for(cfg.jepa)],
           "scenarios": [{"id": i, "title": s["title"], "intent": s["intent"]} for i, s in enumerate(scen)],
           "runs": runs}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
