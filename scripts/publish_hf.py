"""Publish the NLIP-JEPA model and the demo Space to the Hugging Face Hub.

  hf auth login                               # once, with a write token (never commit or share it)
  python scripts/publish_hf.py --dry-run      # build the two upload folders locally and list what would be sent
  python scripts/publish_hf.py                # create/update saad484/guard-nlip-jepa and spaces/saad484/guard-nlip

Model repo: config.json + model.safetensors (pickle-free) converted from models/jepa_minilm_s0.pt, and the model card
hf/model/README.md. Space: --space-kind static (default, free): demo/console.html as index.html + the recorded runs
(demo/recorded_runs.json, from scripts/record_console.py); --space-kind docker (needs a PRO account on Hugging Face):
the live console, hf/space/Dockerfile + src/ + demo/.
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPACE_FILES = ["pyproject.toml", "LICENSE"]
SPACE_DIRS = ["src", "demo"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info")


def build_model(dst: Path, ckpt: Path) -> None:
    from guard_nlip.jepa.model import JEPAScorer

    JEPAScorer.load(str(ckpt), "cpu").save_pretrained(str(dst))
    shutil.copy(ROOT / "hf" / "model" / "README.md", dst / "README.md")


def build_static_space(dst: Path) -> None:
    rec = ROOT / "demo" / "recorded_runs.json"
    if not rec.exists():
        raise SystemExit("demo/recorded_runs.json missing: run python scripts/record_console.py first")
    shutil.copy(ROOT / "demo" / "console.html", dst / "index.html")
    shutil.copy(rec, dst / "recorded_runs.json")
    shutil.copy(ROOT / "hf" / "space" / "README_static.md", dst / "README.md")


def build_space(dst: Path) -> None:
    for f in SPACE_FILES:
        shutil.copy(ROOT / f, dst / f)
    for d in SPACE_DIRS:
        shutil.copytree(ROOT / d, dst / d, ignore=SKIP)
    shutil.copy(ROOT / "hf" / "space" / "Dockerfile", dst / "Dockerfile")
    shutil.copy(ROOT / "hf" / "space" / "README.md", dst / "README.md")   # the Space page (with the HF config header)


def listing(d: Path) -> list[str]:
    return sorted(str(p.relative_to(d)).replace("\\", "/") for p in d.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="saad484")
    ap.add_argument("--model-repo", default="guard-nlip-jepa")
    ap.add_argument("--space-repo", default="guard-nlip")
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "jepa_minilm_s0.pt"))
    ap.add_argument("--space-kind", choices=["static", "docker"], default="static")
    ap.add_argument("--skip-model", action="store_true", help="only (re)publish the Space")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if not Path(a.ckpt).exists():
        raise SystemExit(f"{a.ckpt} not found: train it first (./run_all.sh step 1, or "
                         "python -m guard_nlip.jepa.train --encoder sentence-transformers/all-MiniLM-L6-v2 --seed 0 "
                         "--out models/jepa_minilm_s0.pt)")
    work = Path(tempfile.mkdtemp(prefix="guard_nlip_hf_"))
    model_dir, space_dir = work / "model", work / "space"
    model_dir.mkdir()
    space_dir.mkdir()
    build_model(model_dir, Path(a.ckpt))
    (build_static_space if a.space_kind == "static" else build_space)(space_dir)
    model_id, space_id = f"{a.user}/{a.model_repo}", f"{a.user}/{a.space_repo}"
    print(f"model  {model_id}: {listing(model_dir)}")
    print(f"space  {space_id}: {len(listing(space_dir))} files, e.g. {listing(space_dir)[:6]}")
    if a.dry_run:
        print(f"dry run: nothing uploaded; folders in {work}")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    if not a.skip_model:
        api.create_repo(model_id, repo_type="model", exist_ok=True)
        api.upload_folder(repo_id=model_id, repo_type="model", folder_path=str(model_dir),
                          commit_message="NLIP-JEPA (MiniLM, seed 0), safetensors")
    api.create_repo(space_id, repo_type="space", space_sdk=a.space_kind, exist_ok=True)
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(space_dir),
                      commit_message=f"Guard-NLIP console ({a.space_kind})")
    print(f"done: https://huggingface.co/{model_id}  and  https://huggingface.co/spaces/{space_id} (building)")


if __name__ == "__main__":
    main()
