"""Mide la precisión del OCR sobre una carpeta de captchas etiquetados.
Los archivos deben llamarse CODIGO.png o CODIGO_loquesea.png (p. ej. HBTQ8_123.png).

Uso:
  python tools/evaluar.py samples
  python tools/evaluar.py "%APPDATA%\\ImeiOCR\\dataset" --knn
  (--knn evalúa con validación cruzada: cada captcha se prueba con un
   modelo entrenado con todos los demás)
"""
import glob, os, sys, shutil, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
import cv2, numpy as np
import ocr

folder = os.path.expandvars(sys.argv[1] if len(sys.argv) > 1 else "samples")
use_knn = "--knn" in sys.argv
tess = ocr.find_tesseract()
if tess and ocr.pytesseract:
    ocr.pytesseract.pytesseract.tesseract_cmd = tess
files = sorted(glob.glob(os.path.join(folder, "*.png")))
ok = chars = 0
for f in files:
    label = os.path.basename(f).split("_")[0].split(".")[0].upper()
    img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
    trainer = None
    if use_knn:
        tmp = tempfile.mkdtemp()
        for g in files:
            if g != f:
                shutil.copy(g, tmp)
        trainer = ocr.Trainer(tmp)
    code, _ = ocr.solve(img, trainer)
    good = sum(a == b for a, b in zip(code, label))
    chars += good; ok += code == label
    print(f"{'OK ' if code == label else 'MAL'} {label} -> {code}")
n = max(1, len(files))
print(f"\nCaptchas completos: {ok}/{len(files)} ({100*ok/n:.0f}%)  ·  caracteres: {100*chars/(5*n):.0f}%")
