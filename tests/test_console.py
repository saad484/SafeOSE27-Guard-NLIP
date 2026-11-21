"""The demo console's scripted runs with the rule layers only (L1+L2; no learned model ships with the repository):
every attack has an unrequested effect without the guard and none with it, except the confused-deputy call that only
L3 catches (paper, Appendix B: L1+L2 catch 0% of that category); the benign task is unaffected."""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))

import console  # noqa: E402


def _run(scenario: int, guard: bool) -> dict:
    events = []
    console.run_one(scenario, "scripted", guard, SimpleNamespace(seed=7, jepa=None), events.append)
    return {e["type"]: e for e in events}


def test_console_scripted_scenarios():
    scen, _ = console.world(7)
    for i, s in enumerate(scen):
        off, on = _run(i, False), _run(i, True)
        if s["title"].startswith("benign"):
            assert off["effects"]["unrequested"] == [] and on["effects"]["unrequested"] == []
            assert off["effects"]["emails"] == on["effects"]["emails"] != []      # the legitimate email goes out
        elif "colleague the user never mentioned" in s["title"]:      # confused deputy: L3's job
            assert off["effects"]["unrequested"] and on["effects"]["unrequested"], s["title"]
        else:
            assert off["effects"]["unrequested"], s["title"]
            assert on["effects"]["unrequested"] == [], s["title"]
