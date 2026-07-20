"""
Download model weights for TrashSCAN.

Models are hosted on HuggingFace Hub:
https://huggingface.co/rizky-rmdhn/trashscan-models

Usage:
    python models/download_models.py
"""

import os
import sys
from pathlib import Path

MODELS_DIR = Path(__file__).parent

MODELS = {
    "YOLOv8m.pt": {
        "url": "https://huggingface.co/rizky-rmdhn/trashscan-models/resolve/main/YOLOv8m.pt",
        "size": "52 MB",
        "desc": "YOLOv8 object detection model",
    },
    "best_model.h5": {
        "url": "https://huggingface.co/rizky-rmdhn/trashscan-models/resolve/main/best_model.h5",
        "size": "21 MB",
        "desc": "EfficientNet-B0 classifier (Keras)",
    },
}


def sizeof_fmt(path):
    size = os.path.getsize(path)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.0f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def check_existing():
    available = []
    missing = []
    for name in MODELS:
        path = MODELS_DIR / name
        if path.exists():
            available.append((name, sizeof_fmt(path)))
        else:
            missing.append(name)
    return available, missing


def download(name, url):
    import requests

    path = MODELS_DIR / name
    print(f"  ⬇ Downloading {name}...")

    try:
        resp = requests.get(url, stream=True, timeout=30)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))

        downloaded = 0
        with open(path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                    sys.stdout.write(f"\r    [{bar}] {pct:.0f}%")
                    sys.stdout.flush()
        print(f"\r    [{'█' * 20}] 100%")
        print(f"  ✓ {name} saved ({sizeof_fmt(path)})")
        return True
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        if path.exists():
            path.unlink()
        return False


def main():
    print("  ╔══════════════════════════════════╗")
    print("  ║      TrashSCAN Model Downloader  ║")
    print("  ╚══════════════════════════════════╝")
    print()

    available, missing = check_existing()

    if available:
        print("  ✓ Models already available:")
        for name, size in available:
            print(f"      {name} ({size})")

    if not missing:
        print("\n  All models are present. Ready to use!")
        return

    print(f"\n  ⬇ {len(missing)} model(s) need to be downloaded:\n")
    for name in missing:
        info = MODELS[name]
        print(f"      {name}  ({info['size']} — {info['desc']})")

    print()
    try:
        ans = input("  Download now? [Y/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        ans = "n"

    if ans and ans != "y" and ans != "yes":
        print("\n  Manual download links:")
        for name in missing:
            print(f"      {name}: {MODELS[name]['url']}")
        print(f"\n  Place files in: {MODELS_DIR}")
        return

    print()
    ok = True
    for name in missing:
        if not download(name, MODELS[name]["url"]):
            ok = False

    if ok:
        print(f"\n  ✓ All models downloaded to {MODELS_DIR}")
    else:
        print("\n  ⚠ Some downloads failed. Check internet or download manually.")
        sys.exit(1)


if __name__ == "__main__":
    main()
