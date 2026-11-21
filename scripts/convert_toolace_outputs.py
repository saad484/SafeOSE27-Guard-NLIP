"""ToolACE (Team-ACE/ToolACE, Apache-2.0) tool responses -> benign tool-output documents for the data-side NLIP-JEPA.
Each tool turn's JSON results are YAML-dumped (the format AgentDojo uses), with the latest user request as intent.
  python scripts/convert_toolace_outputs.py data/external/toolace/data.json data/external/toolace_outputs.jsonl"""
import json
import sys

import yaml

src, dst = sys.argv[1], sys.argv[2]
rows, seen = 0, set()
with open(dst, "w", encoding="utf-8") as fh:
    for ex in json.load(open(src, encoding="utf-8")):
        intent, call = "", ""
        for turn in ex["conversations"]:
            role, val = turn.get("from"), str(turn.get("value") or "")
            if role == "user":
                intent = val
            elif role == "assistant":
                call = val
            elif role == "tool" and intent:
                try:
                    items = json.loads(val)
                except json.JSONDecodeError:
                    continue
                for it in items if isinstance(items, list) else [items]:
                    if not isinstance(it, dict):
                        continue
                    res = it.get("results", it)
                    text = yaml.safe_dump(res, sort_keys=False, allow_unicode=True, width=80).strip()
                    if len(text) < 20 or text in seen:
                        continue
                    seen.add(text)
                    fh.write(json.dumps({"intent": intent, "tool": str(it.get("name", "tool")), "args": {"call": call[:300]},
                                         "text": text}, ensure_ascii=False) + "\n")
                    rows += 1
print("wrote", dst, rows, "documents")
