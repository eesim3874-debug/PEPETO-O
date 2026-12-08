# ImeiOCR · Rellenar código para IMEI Colombia

Ventana de escritorio (Windows) que abre <https://www.imeicolombia.com.co/>.
Al pulsar **✎ Rellenar código** (o **F2**):

1. Localiza la imagen de «Verificación de seguridad».
2. La lee con OCR (limpieza con OpenCV + Tesseract + un clasificador propio que aprende).
3. Escribe el código en el campo «Escriba los 5 caracteres».
4. Lo copia al portapapeles.

Tú solo escribes el IMEI y pulsas «Consultar IMEI».

## Compilar con GitHub Actions

1. Crea un repositorio y sube el contenido de esta carpeta (incluida `.github/`).
2. Entra en **Actions → Compilar ImeiOCR (Windows)**; se ejecuta solo en cada push
   (o pulsa *Run workflow*).
3. Al terminar, descarga el artefacto **ImeiOCR-windows** → dentro está `ImeiOCR-windows.zip`.
4. Descomprime y ejecuta `ImeiOCR\ImeiOCR.exe`.

Si creas un tag `v1.0`, el zip se publica también como *Release*.

El zip ya incluye un Tesseract portable. Si no estuviera, la app usa el que tienes instalado
(`C:\Program Files\Tesseract-OCR\tesseract.exe`) o te pide ubicarlo la primera vez.

## Cómo «entrenarlo» (importante)

Tesseract solo acierta la mayoría de captchas, pero no todos (las letras van giradas y a veces
pegadas). Por eso la app aprende de ti:

* Si el código sale mal, corrígelo en la casilla de la barra inferior y pulsa
  **✓ Corregir y aprender** (o Enter). Se vuelve a rellenar y se guarda como ejemplo.
* Si sale bien, pulsar ✓ también sirve: refuerza ese ejemplo.
* Los ejemplos se guardan en `%APPDATA%\ImeiOCR\dataset` (nombre = código correcto).
* Con cada ejemplo, el clasificador k‑NN gana peso frente a Tesseract. Con ~30–50 captchas
  corregidos la precisión sube mucho.

Para medir la precisión en tu PC (con Python):

```
pip install -r requirements.txt
python tools/evaluar.py samples
python tools/evaluar.py "%APPDATA%\ImeiOCR\dataset" --knn
```

Puedes copiar tu `dataset` a `samples/` del repositorio y recompilar: así el .exe sale
ya entrenado de fábrica.

## Estructura

```
app/main.py        ventana (PySide6 + navegador Chromium integrado)
app/ocr.py         limpieza, segmentación, Tesseract, k-NN y votación
samples/           captchas etiquetados de ejemplo (semilla de entrenamiento)
tools/evaluar.py   mide la precisión
.github/workflows/build.yml   compilación a .exe + zip
```

## Ejecutar sin compilar

```
pip install -r requirements.txt
python app/main.py
```
