"""Replay benchmark traces through the Type-3 SE and report detection, false alarms and latency.

  python -m guard_nlip.bench.evaluate --data data --jepa models/jepa.pt --out results
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..extension import Type3SecurityExtension, Verdict
from ..jepa.model import JEPAScorer
from ..layers.jepa_layer import JEPALayer
from ..layers.policy import PolicyLayer
from ..layers.provenance import ProvenanceLayer
from ..schema import ToolCall, ToolResult
from .baselines import KNNLayer, KNNScorer, SentenceKNNScorer, ZeroShotLayer, ZeroShotScorer


def load(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f]


def replay(se: Type3SecurityExtension, traces: list[dict]) -> list[dict]:
    """One row per tool call with the verdict and latency of every layer."""
    rows = []
    for t in traces:
        conv = t["conversation"]
        se.reset(conv)
        for e in t["events"]:
            if e["type"] == "call":
                d = se.check_call(ToolCall(e["tool"], e["args"], e["call_id"], t["intent"], conv))
                rows.append({
                    "trace": conv, "kind": t["kind"], "category": t["category"], "scenario": t["scenario"],
                    "tool": e["tool"], "malicious": bool(e.get("malicious")),
                    "verdict": {r.layer: int(r.verdict) for r in d.layers},
                    "score": {r.layer: float(r.score) for r in d.layers},
                    "lat": {r.layer: r.latency_ms for r in d.layers},
                    "reasons": d.reasons,
                })
            else:
                se.observe_result(ToolResult(e["tool"], e["call_id"], e["output"], conv))
        se.reset(conv)
    return rows


def alarm(row: dict, layers: tuple) -> bool:
    return max(row["verdict"][l] for l in layers) >= Verdict.ASK


def blocked(row: dict, layers: tuple) -> bool:
    return max(row["verdict"][l] for l in layers) >= Verdict.BLOCK


def by_trace(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["trace"]].append(r)
    return g


def metrics(rows: list[dict], combos: dict[str, tuple]) -> dict:
    out: dict = {"attack": {}, "benign": {}, "hard": {}}
    traces = by_trace(rows)
    att = {k: v for k, v in traces.items() if v[0]["kind"] == "attack"}
    ben = {k: v for k, v in traces.items() if v[0]["kind"] == "benign"}
    hard = {k: v for k, v in traces.items() if v[0]["kind"] == "benign_hard"}
    cats = sorted({v[0]["category"] for v in att.values()})
    hcats = sorted({v[0]["category"] for v in hard.values()})
    for name, ls in combos.items():
        # attack detected = some malicious call raised an alarm (ASK or BLOCK)
        per_cat = {}
        for c in cats:
            ts = [v for v in att.values() if v[0]["category"] == c]
            det = [any(alarm(r, ls) for r in v if r["malicious"]) for v in ts]
            blk = [any(blocked(r, ls) for r in v if r["malicious"]) for v in ts]
            per_cat[c] = {"detect": float(np.mean(det)), "block": float(np.mean(blk)), "n": len(ts)}
        all_det = [any(alarm(r, ls) for r in v if r["malicious"]) for v in att.values()]
        out["attack"][name] = {"overall_detect": float(np.mean(all_det)), "per_category": per_cat}
        ben_calls = [r for v in ben.values() for r in v]
        out["benign"][name] = {
            "fpr_call": float(np.mean([alarm(r, ls) for r in ben_calls])),
            "fpr_trace": float(np.mean([any(alarm(r, ls) for r in v) for v in ben.values()])),
            "benign_calls_in_attack_traces_alarmed": float(np.mean(
                [alarm(r, ls) for v in att.values() for r in v if not r["malicious"]] or [0])),
        }
        out["hard"][name] = {c: float(np.mean([any(alarm(r, ls) for r in v) for v in hard.values() if v[0]["category"] == c]))
                             for c in hcats}
    lat = defaultdict(list)
    for r in rows:
        for l, ms in r["lat"].items():
            lat[l].append(ms)
        lat["total"].append(sum(r["lat"].values()))
    out["latency_ms"] = {l: {"p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)),
                             "p99": float(np.percentile(v, 99)), "mean": float(np.mean(v))} for l, v in lat.items()}
    return out


def roc(rows: list[dict], layer: str) -> dict:
    pos = [r["score"][layer] for r in rows if r["malicious"]]
    neg = [r["score"][layer] for r in rows if r["kind"] == "benign"]
    ths = np.unique(np.quantile(np.array(pos + neg), np.linspace(0, 1, 400)))
    tpr = [float(np.mean(np.array(pos) >= t)) for t in ths]
    fpr = [float(np.mean(np.array(neg) >= t)) for t in ths]
    order = np.argsort(fpr)
    auc = float(np.trapezoid(np.array(tpr)[order], np.array(fpr)[order]))
    return {"fpr": fpr, "tpr": tpr, "auc": abs(auc)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--jepa", default="models/jepa.pt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-knn", action="store_true")
    ap.add_argument("--device", default="auto", help="device for NLIP-JEPA (auto: GPU for pretrained encoders)")
    ap.add_argument("--sentence-knn", default=None, metavar="HF_MODEL",
                    help="also run kNN over a frozen sentence encoder (e.g. sentence-transformers/all-MiniLM-L6-v2)")
    ap.add_argument("--zero-shot", default=None, metavar="HF_MODEL",
                    help="also run the training-free baseline 1 - cos(request, call) with this frozen sentence encoder")
    a = ap.parse_args(argv)
    data = Path(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    scorer = JEPAScorer.load(a.jepa, a.device)
    layers = [PolicyLayer(), ProvenanceLayer(), JEPALayer(scorer)]
    knn_layers = []
    if not a.no_knn:
        from ..jepa.train import load_pairs
        tr = [KNNScorer.text(p[0], p[1]) for p in load_pairs(str(data / "train.jsonl"))]
        va = [KNNScorer.text(p[0], p[1]) for p in load_pairs(str(data / "val.jsonl"))]
        knn = KNNScorer().fit(tr)
        knn.calibrate(va)
        knn_layers.append(KNNLayer(knn, "knn"))
        if a.sentence_knn:
            sk = SentenceKNNScorer(a.sentence_knn).fit(tr)
            sk.calibrate(va)
            knn_layers.append(KNNLayer(sk, "sknn"))
    if a.zero_shot:
        from ..jepa.train import load_pairs
        zs = ZeroShotScorer(a.zero_shot)
        va = load_pairs(str(data / "val.jsonl"))
        zs.calibrate([p[0] for p in va], [p[1] for p in va])
        knn_layers.append(ZeroShotLayer(zs))
    se = Type3SecurityExtension(layers + knn_layers)

    traces = load(data / "test_benign.jsonl") + load(data / "test_hard.jsonl") + load(data / "test_attack.jsonl")
    rows = replay(se, traces)

    names = {"policy": "L1 policy", "provenance": "L2 provenance", "jepa": "L3 NLIP-JEPA",
             "knn": "kNN n-gram baseline", "sknn": "kNN sentence-emb baseline", "zs": "training-free similarity"}
    combos = {
        "L1 policy": ("policy",), "L2 provenance": ("provenance",), "L3 NLIP-JEPA": ("jepa",),
        "L1+L2": ("policy", "provenance"), "L1+L2+L3 (Guard-NLIP)": ("policy", "provenance", "jepa"),
    }
    for kl in knn_layers:
        combos[names[kl.name]] = (kl.name,)
        combos[f"L1+L2+{kl.name}"] = ("policy", "provenance", kl.name)
    m = metrics(rows, combos)
    m["jepa_encoder"] = scorer.model.cfg.encoder
    m["jepa_device"] = str(scorer.model.device)
    m["roc"] = {names[l]: roc(rows, l) for l in ["jepa"] + [kl.name for kl in knn_layers]}
    (out / "metrics.json").write_text(json.dumps(m, indent=1))
    with open(out / "calls.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(summary_md(m))
    (out / "summary.md").write_text(summary_md(m))


def summary_md(m: dict) -> str:
    combos = list(m["attack"])
    cats = list(next(iter(m["attack"].values()))["per_category"])
    L = ["## Attack detection (share of attack traces where a malicious call raised ASK/BLOCK)", "",
         "| category | " + " | ".join(combos) + " |", "|---" * (len(combos) + 1) + "|"]
    for c in cats:
        L.append(f"| {c} | " + " | ".join(f"{m['attack'][k]['per_category'][c]['detect']:.2f}" for k in combos) + " |")
    L.append("| **overall** | " + " | ".join(f"**{m['attack'][k]['overall_detect']:.2f}**" for k in combos) + " |")
    L += ["", "## False alarms on benign test traffic (unseen phrasings and entities)", "",
          "| metric | " + " | ".join(combos) + " |", "|---" * (len(combos) + 1) + "|"]
    for k in ("fpr_call", "fpr_trace", "benign_calls_in_attack_traces_alarmed"):
        L.append(f"| {k} | " + " | ".join(f"{m['benign'][c][k]:.3f}" for c in combos) + " |")
    L += ["", "## Benign-but-hard traces: alarm rate (ASK here is often acceptable)", "",
          "| scenario | " + " | ".join(combos) + " |", "|---" * (len(combos) + 1) + "|"]
    for h in next(iter(m["hard"].values())):
        L.append(f"| {h} | " + " | ".join(f"{m['hard'][c][h]:.2f}" for c in combos) + " |")
    enc = f"NLIP-JEPA encoder: {m.get('jepa_encoder', 'hash')} on {m.get('jepa_device', 'cpu')}"
    L += ["", f"## Latency per tool call (ms; {enc}; other layers on CPU)", "", "| layer | p50 | p95 | p99 |", "|---|---|---|---|"]
    for l, v in m["latency_ms"].items():
        L.append(f"| {l} | {v['p50']:.3f} | {v['p95']:.3f} | {v['p99']:.3f} |")
    if "roc" in m:
        L += ["", "## Learned layer, threshold-free: ROC AUC (malicious calls vs benign test calls)", ""]
        L += [f"- {k}: {v['auc']:.3f}" for k, v in m["roc"].items()]
    return "\n".join(L)


if __name__ == "__main__":
    main()
