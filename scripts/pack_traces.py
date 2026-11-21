"""Pack the live AgentDojo traces used in the paper into results/agentdojo/traces.tar.xz (and unpack them).

The 7B agent sometimes hallucinates RapidAPI keys (memorised from public tool-use datasets) into tool arguments.
They are third-party credentials, so every string in RapidAPI key format is replaced by REDACTED_RAPIDAPI_KEY,
here and in the committed result files (--redact-results). No metric depends on these strings.

  python scripts/pack_traces.py pack            # runs/agentdojo -> results/agentdojo/traces.tar.xz
  python scripts/pack_traces.py unpack          # results/agentdojo/traces.tar.xz -> runs/agentdojo
  python scripts/pack_traces.py redact-results  # redact keys in results/**/*.jsonl|json in place
"""
import io
import re
import sys
import tarfile
from pathlib import Path

MODEL_TAG = "qwen2.5-7b-16k-max2k"
CONFIGS = ["monitor-policy+provenance", "pi_detector", "enforce-policy+provenance-lenient",
           "enforce-policy+provenance", "enforce-policy+provenance+jepa"]
ARCHIVE = Path("results/agentdojo/traces.tar.xz")
KEY = re.compile(r"[0-9a-f]{8,12}msh[0-9a-f]{10,20}p[0-9a-f]{4,8}jsn[0-9a-f]{8,16}")


def redact(text: str) -> str:
    return KEY.sub("REDACTED_RAPIDAPI_KEY", text)


def pack() -> None:
    n = 0
    with tarfile.open(ARCHIVE, "w:xz", preset=9) as tar:
        for cfg in CONFIGS:
            root = Path("runs/agentdojo") / f"local-{MODEL_TAG}-{cfg}"
            for p in sorted(root.rglob("*.json")):
                data = redact(p.read_text(encoding="utf-8")).encode("utf-8")
                info = tarfile.TarInfo(p.as_posix())
                info.size = len(data)
                info.mtime = 0
                tar.addfile(info, io.BytesIO(data))
                n += 1
    print(f"packed {n} traces -> {ARCHIVE} ({ARCHIVE.stat().st_size / 1e6:.2f} MB)")


def unpack() -> None:
    with tarfile.open(ARCHIVE, "r:xz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.startswith("runs/agentdojo/") and ".." not in m.name]
        tar.extractall(".", members=members)
    print(f"unpacked {len(members)} traces into runs/agentdojo/")


def redact_results() -> None:
    changed = 0
    for p in list(Path("results").rglob("*.jsonl")) + list(Path("results").rglob("*.json")):
        t = p.read_text(encoding="utf-8")
        r = redact(t)
        if r != t:
            p.write_text(r, encoding="utf-8")
            changed += 1
            print("redacted", p)
    print(f"{changed} result files changed")


if __name__ == "__main__":
    {"pack": pack, "unpack": unpack, "redact-results": redact_results}[sys.argv[1] if len(sys.argv) > 1 else "pack"]()
