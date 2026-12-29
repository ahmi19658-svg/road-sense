"""Run inside the roadsense folder: python ml/convert_karachi.py
Karachi labels (0 pothole, 1 crack) -> project labels (0 long, 1 trans, 2 alligator, 3 pothole)."""
import sys
from pathlib import Path
import cv2

SRC, DST = Path("karachi_own"), Path("data/karachi")
KEYS = {ord("1"): 0, ord("2"): 1, ord("3"): 2}

files = [(s, f) for s in ("train", "val", "test") for f in sorted((SRC / s / "images").glob("*.jpg"))]
if not files:
    sys.exit("No images found. Put the karachi_own folder inside the roadsense folder.")

for n, (split, f) in enumerate(files, 1):
    out_img = DST / split / "images" / f.name
    out_txt = DST / split / "labels" / (f.stem + ".txt")
    if out_txt.exists():  # already done, so you can stop and resume
        continue
    label = SRC / split / "labels" / (f.stem + ".txt")
    if not label.exists():
        print("SKIPPED, no label file:", f.name)
        continue
    img = cv2.imread(str(f))
    h, w = img.shape[:2]
    lines = []
    for row in label.read_text().splitlines():
        if not row.strip():
            continue
        c, cx, cy, bw, bh = row.split()[:5]
        if int(c) == 0:
            lines.append(f"3 {cx} {cy} {bw} {bh}")
            continue
        view = img.copy()
        x, y, a, b = float(cx) * w, float(cy) * h, float(bw) * w / 2, float(bh) * h / 2
        cv2.rectangle(view, (int(x - a), int(y - b)), (int(x + a), int(y + b)), (0, 255, 255), 6)
        scale = 800 / max(h, w)
        view = cv2.resize(view, None, fx=scale, fy=scale)
        cv2.imshow("1=longitudinal 2=transverse 3=alligator d=delete q=quit", view)
        key = 0
        while key not in (*KEYS, ord("d"), ord("q")):
            key = cv2.waitKey(0) & 0xFF
        if key == ord("q"):
            sys.exit("Stopped. Run again to continue.")
        if key in KEYS:
            lines.append(f"{KEYS[key]} {cx} {cy} {bw} {bh}")
    out_img.parent.mkdir(parents=True, exist_ok=True)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), img)
    out_txt.write_text("\n".join(lines))
    print(f"{n}/{len(files)} {split} {f.name}")
print("Done. Output is in", DST)
