import os
import sys

BANNER = r"""
╔══════════════════════════════════╗
║        TrashSCAN v1.0           ║
║  Waste Detection & Classification ║
╚══════════════════════════════════╝
"""

COLORS = {
    "green": "\033[92m",
    "red": "\033[91m",
    "blue": "\033[94m",
    "yellow": "\033[93m",
    "gray": "\033[90m",
    "bold": "\033[1m",
    "reset": "\033[0m",
}


def c(text, color):
    c_val = COLORS.get(color, "")
    return f"{c_val}{text}{COLORS['reset']}" if c_val else text


def print_banner():
    print(BANNER)


def print_detection_table(detections):
    if not detections:
        print(f"\n  {c('Tidak ada objek terdeteksi.', 'yellow')}")
        return

    n_org = sum(1 for d in detections if d["label"] == "organik")
    n_anr = sum(1 for d in detections if d["label"] == "anorganik")

    print(f"\n  {c('Hasil Deteksi:', 'bold')}")
    print(f"  {c('─' * 50, 'gray')}")
    print(f"  {'#':<4} {'Kategori':<14} {'Confidence':<12} {'Posisi'}")
    print(f"  {c('─' * 50, 'gray')}")

    for d in detections:
        tag = "🟢" if d["label"] == "organik" else "🔴"
        lbl = d["label"]
        conf = f"{d['conf']:.1f}%"
        x1, y1, x2, y2 = d["box"]
        coord = f"({x1},{y1})→({x2},{y2})"
        print(f"  {d['no']:<4} {tag} {lbl:<12} {conf:<12} {coord}")

    print(f"  {c('─' * 50, 'gray')}")
    print(f"  {c(f'Total: {len(detections)} objek', 'blue')}  "
          f"{c(f'{n_org} Organik', 'green')}  "
          f"{c(f'{n_anr} Anorganik', 'red')}")
    print()


def find_model(model_name):
    """Look for model file in several locations."""
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    search_paths = [
        os.path.join(os.path.dirname(__file__), "models", model_name),
        os.path.join(root_dir, "models", model_name),
        os.path.join(os.getcwd(), model_name),
    ]
    for p in search_paths:
        p = os.path.abspath(p)
        if os.path.exists(p):
            return p
    return None
