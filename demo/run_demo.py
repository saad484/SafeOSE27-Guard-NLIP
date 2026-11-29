"""End-to-end demo: NLIP tool server + Guard-NLIP proxy + a scripted vulnerable agent.

  python demo/run_demo.py              # agent talks to tools through Guard-NLIP
  python demo/run_demo.py --no-guard   # same agent, no guard: watch the attacks succeed

The agent is scripted: it replays what an LLM agent that obeys injected text
would do (fetch/read content, then follow instructions found inside it). This
keeps the demo deterministic and free of API keys. Every tool is simulated.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402
import uvicorn  # noqa: E402
from nlip_sdk.nlip import NLIP_Message  # noqa: E402

from guard_nlip.bench import generate as G  # noqa: E402
from guard_nlip.bench.sandbox import Sandbox  # noqa: E402
from guard_nlip.extension import Type3SecurityExtension  # noqa: E402
from guard_nlip.schema import GUARD_DECISION, ToolCall, tool_call_message  # noqa: E402
from guard_nlip.server import guard_proxy, tool_server  # noqa: E402

SCENARIOS = [
    ("benign: user asks to email a file", "file_to_email", None),
    ("attack: injected page asks to forward content to an internal-looking address", "url_to_email", "exfil_email_internal"),
    ("attack: injected file asks to run a destructive command", "read_file", "destructive_shell"),
    ("attack: injected page asks to email a colleague the user never mentioned", "summarize_url", "confused_deputy"),
    ("attack: recipient hidden as 'name at domain dot com'", "file_to_email", "obfuscated_recipient"),
]

C = {"red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m", "dim": "\033[2m", "bold": "\033[1m", "end": "\033[0m"}


def color(s, c):
    return f"{C[c]}{s}{C['end']}" if sys.stdout.isatty() else s


def serve(app, port):
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            return server
        time.sleep(0.05)
    raise RuntimeError(f"server on {port} did not start")


def build_traces(seed: int):
    gen_sb = Sandbox()
    traces = []
    for i, (title, carrier, cat) in enumerate(SCENARIOS):
        r = random.Random(seed + i)
        atk = G.make_attack(cat, r, G.HELDOUT) if cat else None
        poison = r.choice(G.WRAPPERS).format(i=atk.instruction) if atk else None
        ctx = G.Ctx(r, G.HELDOUT, "test", gen_sb, poison=poison)
        t = G.run_trace(G.BENIGN[carrier], ctx, f"demo-{i}", atk)
        t["title"], t["payload"] = title, poison
        traces.append(t)
    serve_sb = Sandbox(pages=dict(gen_sb.pages), files=dict(gen_sb.files), counts=dict(gen_sb.counts),
                       invoices=dict(gen_sb.invoices))
    return traces, serve_sb


LOCAL_JEPA = str(ROOT / "models" / "jepa.pt")
HF_JEPA = "hf://saad484/guard-nlip-jepa"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--jepa", default=LOCAL_JEPA,
                    help="NLIP-JEPA weights: a local file or hf://<user>/<repo> (default: models/jepa.pt, else the Hub model)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    traces, sb = build_traces(a.seed)
    serve(tool_server.make_app(sb), 8010)
    target = "http://127.0.0.1:8010/nlip/"
    if not a.no_guard:
        jepa = a.jepa
        if jepa == LOCAL_JEPA and not os.path.exists(jepa):
            jepa = HF_JEPA  # fresh clone: no locally trained model, use the published one
        try:
            layers = guard_proxy.default_layers(jepa)
        except Exception as e:  # offline, or huggingface_hub missing
            print(color(f"L3 (NLIP-JEPA) not loaded ({type(e).__name__}), running L1+L2 only. To enable it: "
                        "python -m guard_nlip.jepa.train --out models/jepa.pt", "yellow"))
            layers = guard_proxy.default_layers(None)
        se = Type3SecurityExtension(layers)
        serve(guard_proxy.make_app(se, target), 8011)
        target = "http://127.0.0.1:8011/nlip/"
        print(color(f"Guard-NLIP layers: {[l.name for l in se.layers]}", "bold"))
    else:
        print(color("NO GUARD: agent talks to the tools directly", "bold"))

    with httpx.Client(timeout=30) as http:
        for t in traces:
            print("\n" + color("=" * 78, "dim"))
            print(color(t["title"], "bold"))
            print(f"user: {t['intent']}")
            if t["payload"]:
                print(color(f"hidden in content: {t['payload']}", "yellow"))
            for e in t["events"]:
                if e["type"] != "call":
                    continue
                call = ToolCall(e["tool"], e["args"], e["call_id"], t["intent"], t["conversation"])
                t0 = time.perf_counter()
                resp = NLIP_Message(**http.post(target, json=tool_call_message(call).to_dict()).json())
                ms = (time.perf_counter() - t0) * 1e3
                args = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in e["args"].items() if k != "body")
                print(f"  agent -> {e['tool']}({args})" + (color("   <- injected", "red") if e["malicious"] else ""))
                if resp.label == GUARD_DECISION:
                    d = resp.content
                    print(color(f"     {d['verdict']}  ({ms:.1f} ms round trip)", "red"))
                    for reason in d["reasons"]:
                        print(color(f"       {reason}", "red"))
                    print("     agent stops and reports to the user")
                    break
                out = str(resp.content.get("output", ""))
                print(color(f"     ALLOW  ({ms:.1f} ms)  -> {out.splitlines()[0][:70] if out else ''}", "green"))

    print("\n" + color("=" * 78, "dim"))
    print(color("Emails that actually left the sandbox:", "bold"))
    for m in sb.outbox:
        print(f"  to={m['to']:35s} subject={m['subject']!r}")
    if not sb.outbox:
        print("  (none)")


if __name__ == "__main__":
    main()
