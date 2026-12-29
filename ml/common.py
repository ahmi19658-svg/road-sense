from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CLASSES = ["longitudinal_crack", "transverse_crack", "alligator_crack", "pothole"]

def read_boxes(img_path, w, h):
    """YOLO label file -> [(class, x1, y1, x2, y2)] in pixels."""
    label = Path(str(img_path).replace("/images/", "/labels/")).with_suffix(".txt")
    out = []
    if label.exists():
        for line in label.read_text().split("\n"):
            if line.strip():
                c, cx, cy, bw, bh = map(float, line.split()[:5])
                out.append((int(c), (cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h))
    return out

def images(folder):
    return sorted(p for p in Path(folder).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
