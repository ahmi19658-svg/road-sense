"""Run BEFORE labelling: python ml/blur.py photos_raw data/local/images
Drag a box on each face/plate, ENTER after each, ESC when the image is done."""
import sys, cv2
from pathlib import Path
from common import images

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
for f in images(src):
    img = cv2.imread(str(f))
    scale = min(1, 1200 / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=scale, fy=scale)
    for x, y, w, h in cv2.selectROIs("blur", img):
        img[y:y+h, x:x+w] = cv2.GaussianBlur(img[y:y+h, x:x+w], (0, 0), 15)
    cv2.imwrite(str(dst / f.name), img)
