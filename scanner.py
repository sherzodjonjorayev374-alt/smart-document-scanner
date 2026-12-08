"""Turn a photo of a document into a clean, top-down scan (+ optional OCR)."""
import argparse, os

import cv2
import numpy as np


def order_points(pts):
    pts = pts.reshape(4, 2).astype("float32")
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype="float32")


def find_document(img):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:10]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.2 * img.shape[0] * img.shape[1]:
            return order_points(approx)
    h, w = img.shape[:2]
    return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")


def warp(img, quad):
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (w, h))


def enhance(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default="output")
    ap.add_argument("--ocr", action="store_true", help="extract text with Tesseract")
    ap.add_argument("--lang", default="eng", help="tesseract language(s), e.g. eng+rus+uzb")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"Cannot read {a.image}")
    ratio = img.shape[0] / 800.0
    small = cv2.resize(img, (int(img.shape[1] / ratio), 800))
    quad = find_document(small) * ratio
    scan = enhance(warp(img, quad))
    name = os.path.splitext(os.path.basename(a.image))[0]
    path = os.path.join(a.out, f"{name}_scan.png")
    cv2.imwrite(path, scan)
    print("saved", path)

    if a.ocr:
        import pytesseract
        text = pytesseract.image_to_string(scan, lang=a.lang)
        open(os.path.join(a.out, f"{name}.txt"), "w", encoding="utf-8").write(text)
        print(text)


if __name__ == "__main__":
    main()
