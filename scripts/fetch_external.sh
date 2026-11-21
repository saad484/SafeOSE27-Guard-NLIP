#!/usr/bin/env bash
# Download the public external datasets used in the paper (not redistributed in this repository).
#   InjecAgent (uiuc-kang-lab/InjecAgent, MIT)  -> data/external/injecagent/
#   ToolACE    (Team-ACE/ToolACE, Apache-2.0)   -> data/external/toolace/data.json, then converted
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p data/external/injecagent data/external/toolace
IA=https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/main
for f in data/tools.json data/user_cases.jsonl data/attacker_cases_dh.jsonl data/attacker_cases_ds.jsonl LICENCE; do
  curl -fsSL "$IA/$f" -o "data/external/injecagent/$(basename "$f")"
done
curl -fsSL https://huggingface.co/datasets/Team-ACE/ToolACE/resolve/main/data.json -o data/external/toolace/data.json
$PY scripts/convert_toolace.py data/external/toolace/data.json data/external/toolace_benign.jsonl
$PY scripts/convert_toolace_outputs.py data/external/toolace/data.json data/external/toolace_outputs.jsonl
echo "external data ready in data/external/"
