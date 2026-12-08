<h1 align="center">📄 Smart Document Scanner</h1>
<p align="center">
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/Tesseract-OCR-3C873A?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white"/>
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>
</p>

<p align="center">A CamScanner-style pipeline built from classic computer vision — no deep learning required.</p>

## 🔬 Pipeline
```
photo → grayscale + blur → Canny edges → largest 4-point contour
      → perspective transform (top-down) → adaptive threshold → OCR (optional)
```

## 🚀 Usage
```bash
pip install -r requirements.txt
python scanner.py receipt.jpg
python scanner.py page.jpg --ocr --lang eng+rus
```
OCR needs [Tesseract](https://github.com/tesseract-ocr/tesseract) installed on your system.

## 📄 License
MIT © Sherzodjon Jorayev
