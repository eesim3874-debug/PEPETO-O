"""Motor OCR para los captchas de imeicolombia.com.co.

Pipeline:
 1. Limpieza: se quedan los píxeles oscuros y saturados (letras), se borran
    puntos de ruido y líneas finas con apertura morfológica.
 2. Segmentación en componentes conectados -> 5 caracteres (une o parte
    componentes si hace falta).
 3. Reconocimiento:
      a) clasificador k-NN entrenado con tus correcciones (si hay datos)
      b) Tesseract por carácter (psm 10) + Tesseract por línea (psm 7/8)
    y votación entre todos los resultados.
"""
import os, glob, re, shutil
import cv2
import numpy as np

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
N_CHARS = 5
CELL = 32

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None


def find_tesseract(base_dir=None):
    cands = []
    if base_dir:
        cands.append(os.path.join(base_dir, "tesseract", "tesseract.exe"))
    cands += [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return shutil.which("tesseract")


# --------------------------------------------------------------- limpieza
def clean(bgr, dark=125):
    """Devuelve máscara binaria (255 = tinta) a altura normalizada 120 px."""
    h = 120
    bgr = cv2.resize(bgr, (int(bgr.shape[1] * h / bgr.shape[0]), h),
                     interpolation=cv2.INTER_CUBIC)
    bgr = cv2.medianBlur(bgr, 3)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # letras: oscuras. El fondo y los puntos son claros/pastel.
    mask = ((gray < dark) | ((hsv[..., 2] < dark + 25) & (hsv[..., 1] > 60))).astype(np.uint8) * 255
    # quitar líneas finas y puntos
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if a >= 120 and hh >= 18:
            out[lab == i] = 255
    return out


# ----------------------------------------------------------- segmentación
def _bbox(m):
    ys, xs = np.where(m > 0)
    if len(xs) == 0:
        return 0, 0, 0, 0
    return xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1


def _split_erode(m, parts):
    """Intenta separar letras pegadas erosionando hasta que el bloque se
    rompa en `parts` núcleos grandes; luego reparte los píxeles originales
    al núcleo más cercano."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    total = np.count_nonzero(m)
    e = m.copy()
    for _ in range(10):
        e = cv2.erode(e, k)
        n, lab, st, _ = cv2.connectedComponentsWithStats(e, 8)
        if n <= 1:
            return None
        area_e = st[1:, 4].sum()
        big = [i for i in range(1, n) if st[i, 4] > 0.12 * area_e]
        if len(big) == parts:
            # ¿núcleos razonablemente separados en horizontal?
            dists = []
            for i in big:
                inv = np.where(lab == i, 0, 255).astype(np.uint8)
                dists.append(cv2.distanceTransform(inv, cv2.DIST_L2, 3))
            owner = np.argmin(np.stack(dists), axis=0)
            out = []
            for j in range(parts):
                p = np.where((owner == j) & (m > 0), 255, 0).astype(np.uint8)
                if np.count_nonzero(p) < 0.1 * total:
                    return None
                out.append(p)
            return out
        if len(big) > parts:
            return None
    return None


def _quick_score(piece):
    """Confianza de Tesseract para una pieza (0..1); sirve para elegir corte."""
    x, y, w, h = _bbox(piece)
    if w == 0:
        return 0.0
    ch = piece[y:y + h, x:x + w]
    n = cv2.resize(normalize(ch), (80, 80), interpolation=cv2.INTER_CUBIC)
    img = 255 - cv2.copyMakeBorder(n, 30, 30, 30, 30, cv2.BORDER_CONSTANT, 0)
    t, c = _tess_conf(img, 10)
    return c / 100.0 if t else 0.0


def _split(m, parts):
    cands = []
    r = _split_erode(m, parts)
    if r is not None:
        cands.append(r)
    for pen in (0.8, 0.2):
        for off in (-0.12, 0.0, 0.12):
            cands.append(_split_cut(m, parts, pen, off))
    if len(cands) == 1 or pytesseract is None:
        return cands[0]
    best, best_s = cands[0], -1
    for c in cands:
        sc = sum(_quick_score(p) for p in c)
        if sc > best_s:
            best, best_s = c, sc
    return best


def _split_cut(m, parts, pen=0.8, off=0.0):
    """Parte una máscara (varios caracteres pegados) con cortes inclinados,
    buscando la línea con menos tinta para cada ángulo de cursiva."""
    x, y, w, h = _bbox(m)
    ys, xs = np.where(m > 0)
    yc = y + h / 2
    pieces = [m]
    for k in range(1, parts):
        target = x + w * (k / parts + off)
        best = None
        for sh in np.linspace(-0.6, 0.6, 13):
            proj = xs + sh * (ys - yc)               # coordenada "desinclinada"
            lo, hi = target - w / (2.5 * parts), target + w / (2.5 * parts)
            for c in np.arange(lo, hi, 1.0):
                ink = np.count_nonzero(np.abs(proj - c) < 1.0)
                score = ink + pen * abs(c - target)
                if best is None or score < best[0]:
                    best = (score, sh, c)
        _, sh, c = best
        last = pieces.pop()
        ly, lx = np.where(last > 0)
        proj = lx + sh * (ly - yc)
        left = np.zeros_like(m); right = np.zeros_like(m)
        sel = proj < c
        left[ly[sel], lx[sel]] = 255
        right[ly[~sel], lx[~sel]] = 255
        pieces += [left, right]
    return pieces


def segment(mask, n=N_CHARS):
    """Devuelve lista de imágenes recortadas (una por carácter), de izq. a der."""
    nl, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    items = [(lab == i).astype(np.uint8) * 255 for i in range(1, nl)]
    items.sort(key=lambda m: _bbox(m)[0])
    # unir piezas que se solapan mucho en horizontal (trozos de una letra)
    merged = []
    for m in items:
        if merged:
            px, _, pw, _ = _bbox(merged[-1]); bx, _, bw, _ = _bbox(m)
            ov = min(px + pw, bx + bw) - max(px, bx)
            if ov > 0.6 * min(pw, bw):
                merged[-1] = cv2.bitwise_or(merged[-1], m)
                continue
        merged.append(m)
    items = merged
    # partir los bloques más anchos mientras falten caracteres
    guard = 0
    while 0 < len(items) < n and guard < 10:
        guard += 1
        i = max(range(len(items)), key=lambda j: _bbox(items[j])[2])
        _, _, w, h = _bbox(items[i])
        missing = n - len(items)
        parts = min(missing + 1, max(2, int(round(w / (0.75 * h)))))
        items = items[:i] + _split(items[i], parts) + items[i + 1:]
        items.sort(key=lambda m: _bbox(m)[0])
    while len(items) > n:
        i = min(range(len(items)), key=lambda j: np.count_nonzero(items[j]))
        items.pop(i)
    chars = []
    for m in items:
        x, y, w, h = _bbox(m)
        chars.append(m[y:y + h, x:x + w])
    return chars


def deskew_char(img):
    m = cv2.moments(img, True)
    if abs(m["mu02"]) < 1e-2:
        return img
    skew = m["mu11"] / m["mu02"]
    h, w = img.shape
    M = np.float32([[1, skew, -0.5 * h * skew], [0, 1, 0]])
    pad = int(abs(skew) * h) + 2
    img = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_CONSTANT, 0)
    M[0, 2] += 0
    return cv2.warpAffine(img, M, (img.shape[1], h), flags=cv2.INTER_LINEAR)


def normalize(ch):
    ys, xs = np.where(ch > 0)
    if len(xs) == 0:
        return np.zeros((CELL, CELL), np.uint8)
    ch = ch[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ch.shape
    s = (CELL - 4) / max(h, w)
    ch = cv2.resize(ch, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((CELL, CELL), np.uint8)
    y0 = (CELL - ch.shape[0]) // 2; x0 = (CELL - ch.shape[1]) // 2
    out[y0:y0 + ch.shape[0], x0:x0 + ch.shape[1]] = ch
    return out


_hog = cv2.HOGDescriptor((CELL, CELL), (16, 16), (8, 8), (8, 8), 9)


def features(ch):
    n = normalize(ch)
    return np.concatenate([_hog.compute(n).ravel(),
                           cv2.resize(n, (12, 12)).ravel().astype(np.float32) / 255.0])


def augment(ch):
    """Variaciones de cada carácter para que el k-NN generalice mejor
    (los captchas rotan e inclinan las letras al azar)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pad = cv2.copyMakeBorder(ch, 6, 6, 6, 6, cv2.BORDER_CONSTANT, 0)
    return [ch, deskew_char(ch), _rotate(pad, -10), _rotate(pad, 10),
            cv2.dilate(ch, k), cv2.erode(ch, k)]


# ------------------------------------------------------------- k-NN propio
class Trainer:
    """Guarda captchas etiquetados y entrena un k-NN por carácter."""

    def __init__(self, data_dir, seed_dir=None):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.seed_dir = seed_dir
        self.knn = None
        self.n_samples = 0
        self.retrain()

    def add(self, bgr, label):
        label = label.upper()
        if not re.fullmatch(r"[A-Z0-9]{%d}" % N_CHARS, label):
            return False
        import time
        cv2.imwrite(os.path.join(self.data_dir, f"{label}_{int(time.time()*1000)}.png"), bgr)
        self.retrain()
        return True

    def files(self):
        out = glob.glob(os.path.join(self.data_dir, "*.png"))
        if self.seed_dir and os.path.isdir(self.seed_dir):
            out += glob.glob(os.path.join(self.seed_dir, "*.png"))
        return out

    def retrain(self):
        X, y = [], []
        for f in self.files():
            label = os.path.basename(f).split("_")[0].split(".")[0].upper()
            if len(label) != N_CHARS:
                continue
            img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            chars = segment(clean(img))
            if len(chars) != N_CHARS:
                continue
            for ch, l in zip(chars, label):
                for variant in augment(ch):
                    X.append(features(variant)); y.append(ALPHABET.index(l))
        self.n_samples = len(X) // len(augment(np.zeros((8, 8), np.uint8)))
        if len(X) >= 10:
            self.knn = cv2.ml.KNearest_create()
            self.knn.train(np.array(X, np.float32), cv2.ml.ROW_SAMPLE, np.array(y, np.int32))
        else:
            self.knn = None

    def predict(self, ch):
        """Devuelve (carácter, confianza 0..1) con k-NN ponderado por distancia."""
        if self.knn is None:
            return None, 0.0
        k = 5 if self.n_samples >= 100 else 3
        _, _, neigh, dist = self.knn.findNearest(features(ch)[None].astype(np.float32), k)
        neigh = neigh.ravel().astype(int); dist = dist.ravel()
        w = 1.0 / (1.0 + dist / (dist.min() + 1e-6))      # el más cercano pesa más
        scores = {}
        for n_, w_ in zip(neigh, w):
            scores[n_] = scores.get(n_, 0) + w_
        best = max(scores, key=scores.get)
        share = scores[best] / sum(scores.values())
        exact = 1.0 if dist.min() < 1e-3 else 0.0
        return ALPHABET[best], max(share, exact)

    @property
    def weight(self):
        """Cuanto más entrenado, más manda el k-NN frente a Tesseract."""
        return min(8.0, 1.5 + self.n_samples / 15.0)


# --------------------------------------------------------------- Tesseract
WL = "-c tessedit_char_whitelist=" + ALPHABET


def _tess(img, psm):
    if pytesseract is None:
        return ""
    try:
        t = pytesseract.image_to_string(img, config=f"--oem 1 --psm {psm} {WL}")
    except Exception:
        return ""
    return re.sub(r"[^A-Z0-9]", "", t.upper())


def _tess_conf(img, psm):
    """Devuelve (texto, confianza 0-100) usando image_to_data."""
    if pytesseract is None:
        return "", 0.0
    try:
        d = pytesseract.image_to_data(img, config=f"--oem 1 --psm {psm} {WL}",
                                      output_type=pytesseract.Output.DICT)
    except Exception:
        return "", 0.0
    best = ("", 0.0)
    for t, c in zip(d["text"], d["conf"]):
        t = re.sub(r"[^A-Z0-9]", "", str(t).upper())
        try:
            c = float(c)
        except ValueError:
            c = 0.0
        if t and c > best[1]:
            best = (t[0], c)
    return best


def _rotate(img, ang):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR)


ANGLES = (-28, -14, 0, 14, 28)


def tess_char(ch):
    """Prueba el carácter con varias rotaciones y se queda con lo más votado
    (ponderado por la confianza de Tesseract)."""
    scores = {}
    for ang in ANGLES:
        r = _rotate(cv2.copyMakeBorder(ch, 10, 10, 10, 10, cv2.BORDER_CONSTANT, 0), ang)
        n = cv2.resize(normalize(r), (80, 80), interpolation=cv2.INTER_CUBIC)
        _, n = cv2.threshold(n, 127, 255, cv2.THRESH_BINARY)
        img = 255 - cv2.copyMakeBorder(n, 30, 30, 30, 30, cv2.BORDER_CONSTANT, 0)
        t, c = _tess_conf(img, 10)
        if t:
            scores[t] = scores.get(t, 0) + c / 100.0
    return scores


def tess_line(mask):
    img = 255 - cv2.copyMakeBorder(mask, 20, 20, 30, 30, cv2.BORDER_CONSTANT, 0)
    res = []
    for psm in (7, 8):
        t = _tess(img, psm)
        if len(t) == N_CHARS:
            res.append(t)
    return res


# ----------------------------------------------------------------- público
def solve(bgr, trainer=None):
    """Devuelve (código, detalle) para una imagen BGR del captcha."""
    candidates = {}  # posición -> {char: score}
    line_results = []
    for dark in (125, 105, 145):
        mask = clean(bgr, dark)
        chars = segment(mask)
        line_results += tess_line(mask)
        if len(chars) != N_CHARS:
            continue
        for i, ch in enumerate(chars):
            pos = candidates.setdefault(i, {})
            if trainer is not None:
                c, conf = trainer.predict(ch)
                if c:
                    pos[c] = pos.get(c, 0) + trainer.weight * conf
            if dark == 125 or not trainer or trainer.knn is None:
                for t, sc in tess_char(ch).items():
                    pos[t] = pos.get(t, 0) + sc
    for t in line_results:
        for i, c in enumerate(t):
            candidates.setdefault(i, {})[c] = candidates.get(i, {}).get(c, 0) + 0.3
    code = ""
    for i in range(N_CHARS):
        pos = candidates.get(i)
        code += max(pos, key=pos.get) if pos else "?"
    return code, {"line": line_results, "votes": candidates}
