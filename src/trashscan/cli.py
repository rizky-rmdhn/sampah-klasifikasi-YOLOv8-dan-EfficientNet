#!/usr/bin/env python3
"""TrashSCAN CLI — Waste Detection & Classification from terminal."""

import argparse
import os
import sys
from pathlib import Path

from PIL import Image

from . import __version__
from .pipeline import Pipeline
from .utils import BANNER, print_banner, print_detection_table, c


def cmd_predict(args):
    image_path = args.image
    if not os.path.exists(image_path):
        print(f"  {c('✗ File not found:', 'red')} {image_path}")
        sys.exit(1)

    img = Image.open(image_path).convert("RGB")
    pipe = Pipeline()

    print_banner()
    print(f"  {c('📷 Processing:', 'bold')} {image_path}\n")

    detections, img_result = pipe.run(img, conf=args.conf, iou=args.iou, max_det=args.max_det)

    # save result
    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = Path(image_path).parent
    stem = Path(image_path).stem
    out_path = str(out_dir / f"{stem}_result.jpg")

    Image.fromarray(img_result).save(out_path)

    print_detection_table(detections)
    print(f"  📁 {c('Output:', 'bold')} {out_path}")


def cmd_batch(args):
    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"  {c('✗ Directory not found:', 'red')} {folder}")
        sys.exit(1)

    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        images.extend(folder.glob(ext))
    images.sort()

    if not images:
        print(f"  {c('✗ No images found in:', 'red')} {folder}")
        sys.exit(1)

    if args.output:
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = folder / "hasil"
        out_dir.mkdir(exist_ok=True)

    pipe = Pipeline()
    print_banner()
    print(f"  {c('📁 Batch processing', 'bold')} {len(images)} images from {folder}\n")

    total_org = total_anr = 0
    for i, img_path in enumerate(images, 1):
        img = Image.open(img_path).convert("RGB")
        detections, img_result = pipe.run(img, conf=args.conf, iou=args.iou, max_det=args.max_det)

        out_path = out_dir / f"{img_path.stem}_result.jpg"
        Image.fromarray(img_result).save(str(out_path))

        n_org = sum(1 for d in detections if d["label"] == "organik")
        n_anr = sum(1 for d in detections if d["label"] == "anorganik")
        total_org += n_org
        total_anr += n_anr

        status = f"[{i}/{len(images)}]"
        print(f"  {status} {c(img_path.name, 'bold')} → {len(detections)} objek "
              f"({c(f'{n_org}O', 'green')} / {c(f'{n_anr}A', 'red')})")

    print(f"\n  {c('✓ Selesai!', 'green')} All results saved to {out_dir}")
    print(f"  {c('Total:', 'blue')} {total_org + total_anr} objek "
          f"({c(f'{total_org} Organik', 'green')} / {c(f'{total_anr} Anorganik', 'red')})")


def cmd_web(args):
    import subprocess
    import sys as _sys
    script = os.path.join(os.path.dirname(__file__), "..", "..", "src", "app_keras.py")
    if not os.path.exists(script):
        print(f"  {c('✗ app_keras.py not found', 'red')}")
        _sys.exit(1)
    print(f"  {c('🚀 Launching Streamlit app...', 'bold')}")
    _sys.stdout.flush()
    subprocess.run([_sys.executable, "-m", "streamlit", "run", script])


def cmd_download_models(args):
    print(f"  {c('ℹ Model files are already in the repo:', 'bold')}")
    models_dir = os.path.join(os.path.dirname(__file__), "models")

    src_yolo = os.path.abspath("YOLOv8m.pt")
    src_eff = os.path.abspath("best_model.h5")

    linked = []
    if os.path.exists(src_yolo):
        dst = os.path.join(models_dir, "YOLOv8m.pt")
        if not os.path.exists(dst):
            os.symlink(src_yolo, dst)
            linked.append("YOLOv8m.pt")

    if os.path.exists(src_eff):
        dst = os.path.join(models_dir, "best_model.h5")
        if not os.path.exists(dst):
            os.symlink(src_eff, dst)
            linked.append("best_model.h5")

    if linked:
        print(f"  {c('✓ Linked models:', 'green')} {', '.join(linked)}")
    else:
        print(f"  {c('✓ Models already available.', 'green')}")


MENU_ITEMS = [
    ("📷  Predict Single Image", "Deteksi & klasifikasi 1 file gambar"),
    ("📁  Batch Process Folder", "Proses semua gambar dalam folder"),
    ("🌐  Launch Web App", "Buka Streamlit web interface"),
    ("📦  Link Models", "Symlink model weights ke package"),
    ("❌  Exit", "Keluar"),
]


def show_menu():
    print_banner()
    print(f"  {c('Pilih mode:', 'bold')}\n")
    for i, (title, desc) in enumerate(MENU_ITEMS, 1):
        print(f"  {c(f'[{i}]', 'blue')} {c(title, 'bold')}")
        print(f"      {c(desc, 'gray')}")
    print()


def run_interactive():
    while True:
        show_menu()
        try:
            choice = input(f"  {c('Pilihan [1-5]:', 'yellow')} ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n  {c('Bye!', 'green')}")
            sys.exit(0)

        if choice == "1":
            path = input(f"  {c('Path gambar:', 'yellow')} ").strip()
            if not path:
                continue
            class Args: pass
            a = Args()
            a.image = path
            a.output = None
            a.conf = 0.15
            a.iou = 0.4
            a.max_det = 100
            cmd_predict(a)

        elif choice == "2":
            folder = input(f"  {c('Path folder:', 'yellow')} ").strip()
            if not folder:
                continue
            class Args: pass
            a = Args()
            a.folder = folder
            a.output = None
            a.conf = 0.15
            a.iou = 0.4
            a.max_det = 100
            cmd_batch(a)

        elif choice == "3":
            class Args: pass
            cmd_web(Args())

        elif choice == "4":
            class Args: pass
            cmd_download_models(Args())

        elif choice == "5":
            print(f"  {c('Bye!', 'green')}")
            sys.exit(0)

        print()


def main():
    parser = argparse.ArgumentParser(
        prog="trashscan",
        description="TrashSCAN — Waste Detection & Classification CLI",
    )
    parser.add_argument("--version", action="version", version=f"TrashSCAN v{__version__}")

    sub = parser.add_subparsers(dest="command")

    # predict
    p_predict = sub.add_parser("predict", help="Detect & classify waste in an image")
    p_predict.add_argument("image", help="Path to image file")
    p_predict.add_argument("-o", "--output", help="Output directory (default: same as input)")
    p_predict.add_argument("--conf", type=float, default=0.15, help="Confidence threshold (default: 0.15)")
    p_predict.add_argument("--iou", type=float, default=0.4, help="IoU threshold (default: 0.4)")
    p_predict.add_argument("--max-det", type=int, default=100, help="Max detections (default: 100)")

    # batch
    p_batch = sub.add_parser("batch", help="Process all images in a folder")
    p_batch.add_argument("folder", help="Folder containing images")
    p_batch.add_argument("-o", "--output", help="Output directory (default: folder/hasil)")
    p_batch.add_argument("--conf", type=float, default=0.15)
    p_batch.add_argument("--iou", type=float, default=0.4)
    p_batch.add_argument("--max-det", type=int, default=100)

    # web
    sub.add_parser("web", help="Launch Streamlit web app")

    # download-models
    p_dl = sub.add_parser("download-models", help="Link model files into package")
    p_dl.add_argument("--force", action="store_true", help="Force re-download")

    if len(sys.argv) < 2:
        run_interactive()
        return

    args = parser.parse_args()

    if args.command == "predict":
        cmd_predict(args)
    elif args.command == "batch":
        cmd_batch(args)
    elif args.command == "web":
        cmd_web(args)
    elif args.command == "download-models":
        cmd_download_models(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
