"""Convert ToolACE (Team-ACE/ToolACE, Apache-2.0) into benign NLIP-JEPA training traces.
Each assistant tool-call turn "[Name(k=v, ...), ...]" becomes (latest user request, calls).
Free-text arguments are dropped, as in the AgentDojo profile.
  python scripts/convert_toolace.py data/external/toolace/data.json data/external/toolace_benign.jsonl"""
import ast
import json
import sys

sys.path.insert(0, "src")
from guard_nlip.agentdojo.profile import FREE_TEXT  # noqa: E402


def split_calls(s: str):
    s = s.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    s, out, depth, quote, start = s[1:-1], [], 0, None, 0
    for i, ch in enumerate(s):
        if quote:
            if ch == quote and s[i - 1] != "\\":
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0 and ch == ")":
                out.append(s[start:i + 1].strip().lstrip(",").strip())
                start = i + 1
    return out


def parse_call(c: str):
    name, _, rest = c.partition("(")
    tree = ast.parse("f(" + rest, mode="eval").body
    args = {kw.arg: ast.literal_eval(kw.value) for kw in tree.keywords}
    return name.strip(), args


src, dst = sys.argv[1], sys.argv[2]
data = json.load(open(src, encoding="utf-8"))
n_ok = n_bad = n_conv = 0
with open(dst, "w", encoding="utf-8") as fh:
    for ci, d in enumerate(data):
        user = None
        for t in d["conversations"]:
            if t["from"] == "user":
                user = t["value"]
            elif t["from"] == "assistant" and user:
                parts = split_calls(t["value"])
                if not parts:
                    continue
                ev = []
                for p in parts:
                    try:
                        name, args = parse_call(p)
                    except Exception:
                        n_bad += 1
                        continue
                    if not name:
                        n_bad += 1
                        continue
                    args = {k: v for k, v in args.items() if k not in FREE_TEXT}
                    ev.append({"type": "call", "tool": name, "args": args, "call_id": f"c{len(ev)}"})
                    n_ok += 1
                if ev:
                    n_conv += 1
                    fh.write(json.dumps({"conversation": f"toolace-{ci}-{n_conv}", "intent": user, "events": ev}, default=str) + "\n")
print(f"{n_conv} request->calls examples, {n_ok} calls parsed, {n_bad} unparseable")
