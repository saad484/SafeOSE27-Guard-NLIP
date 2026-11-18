#!/usr/bin/env bash
# Reproduce every number in results/: data -> model -> evaluation -> ablations.
set -euo pipefail
cd "$(dirname "$0")"
python -m guard_nlip.bench.generate --out data --seed 0
python -m guard_nlip.jepa.train --train data/train.jsonl --val data/val.jsonl --out models/jepa.pt
python -m guard_nlip.bench.evaluate --data data --jepa models/jepa.pt --out results
python -m guard_nlip.bench.ablate --data data --out results/ablation.json
