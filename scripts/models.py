"""Fetch or restore the two pinned local models without importing the app."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MODELS = [
    ("core/vehicle.onnx", "mobilint/YOLO11n-seg", "yolo11n-seg.onnx",
     "dcbabbdc3d9ef9d52d0fd0178d2fcc9558a18d59257001da4c474e841385203b"),
    ("engine/models/car_parts_model.onnx", "beaunix/colcar-vision", "car_parts_model.onnx",
     "0aa64f4d1ef79829c41425cb7f9132cd649ac0d5fefca094365e522deed9565e"),
]

def verify(path, sha):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha

def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument("--app", type=Path, help="Copy from an extracted North .app bundle instead of the network")
    group.add_argument("--check", action="store_true", help="Verify only, no downloads")
    opt = p.parse_args()
    for name, repo, filename, sha in MODELS:
        dest = ROOT / name
        if not verify(dest, sha):
            if opt.check:
                raise SystemExit(f"Missing or incorrect {name}. Run .venv/bin/python scripts/models.py")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                f = Path(tmp) / filename
                if opt.app:
                    shutil.copyfile(opt.app / "Contents/Resources/Studio" / name, f)
                else:
                    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
                    print(f"Downloading {url}", flush=True)
                    with urllib.request.urlopen(url, timeout=90) as src, f.open("wb") as out:
                        shutil.copyfileobj(src, out)
                if not verify(f, sha):
                    raise SystemExit(f"Checksum mismatch for {name}. Restore from the v1.0.0 app with --app.")
                os.replace(f, dest)
        print("Verified", name)

if __name__ == "__main__":
    main()
