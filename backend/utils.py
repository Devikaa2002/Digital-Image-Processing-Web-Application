import cv2
import numpy as np


# ── BASIC ADJUSTMENTS ────────────────────────────────────────────────────────

def brightness(img, val):
    return cv2.convertScaleAbs(img, beta=val)


def contrast(img, val):
    return cv2.convertScaleAbs(img, alpha=val)


def gamma_correction(img, gamma):
    inv = 1.0 / gamma
    table = np.array([((i / 255) ** inv) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)


def saturation(img, scale):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def color_temperature(img, temp):
    """Warm (positive) / Cool (negative) shift."""
    out = img.astype(np.float32)
    if temp > 0:
        out[:, :, 2] = np.clip(out[:, :, 2] + temp * 2, 0, 255)   # R up
        out[:, :, 0] = np.clip(out[:, :, 0] - temp, 0, 255)        # B down
    else:
        out[:, :, 0] = np.clip(out[:, :, 0] - temp * 2, 0, 255)    # B up
        out[:, :, 2] = np.clip(out[:, :, 2] + temp, 0, 255)        # R down
    return out.astype(np.uint8)


# ── TRANSFORMS ───────────────────────────────────────────────────────────────

def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, M, (w, h))


def flip(img, mode):
    return cv2.flip(img, mode)


def resize_fixed(img, w, h):
    return cv2.resize(img, (int(w), int(h)))


def crop(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return img
    return img[y1:y2, x1:x2]


def straighten(img, angle):
    """Fine-grain straighten ±45°."""
    return rotate(img, angle)


# ── FILTERS ───────────────────────────────────────────────────────────────────

def apply_filter(img, name):
    if name == "Blur":
        return cv2.GaussianBlur(img, (15, 15), 0)
    elif name == "Motion Blur":
        size = 21
        kernel = np.zeros((size, size))
        kernel[size // 2, :] = np.ones(size) / size
        return cv2.filter2D(img, -1, kernel)
    elif name == "Sharpen":
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(img, -1, kernel)
    elif name == "Grayscale":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    elif name == "Sepia":
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        sepia = cv2.transform(img, kernel)
        return np.clip(sepia, 0, 255).astype(np.uint8)
    elif name == "Vintage":
        out = img.copy().astype(np.float32)
        out[:, :, 0] *= 0.8   # less blue
        out[:, :, 2] *= 1.1   # more red
        out = np.clip(out, 0, 255).astype(np.uint8)
        # slight vignette
        rows, cols = out.shape[:2]
        X, Y = np.meshgrid(np.linspace(-1, 1, cols), np.linspace(-1, 1, rows))
        vignette = 1 - np.clip(np.sqrt(X**2 + Y**2) * 0.7, 0, 1)
        for c in range(3):
            out[:, :, c] = np.clip(out[:, :, c] * vignette, 0, 255).astype(np.uint8)
        return out
    elif name == "Emboss":
        kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]])
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        embossed = cv2.filter2D(gray, -1, kernel) + 128
        return cv2.cvtColor(np.clip(embossed, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return img


# ── ARTISTIC ─────────────────────────────────────────────────────────────────

def artistic(img, mode):
    if mode == "Sketch":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        inv = 255 - gray
        blur = cv2.GaussianBlur(inv, (21, 21), 0)
        sketch = cv2.divide(gray, 255 - blur, scale=256)
        return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

    elif mode == "Pencil Sketch":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (0, 0), 3)
        edges = cv2.divide(gray, blur, scale=256)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    elif mode == "Cartoon":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255,
                                      cv2.ADAPTIVE_THRESH_MEAN_C,
                                      cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(img, 9, 250, 250)
        return cv2.bitwise_and(color, color, mask=edges)

    elif mode == "Glow":
        blur = cv2.GaussianBlur(img, (0, 0), 10)
        return cv2.addWeighted(img, 1.4, blur, 0.6, 0)

    elif mode == "Edge Art":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 80, 160)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    return img


# ── CLEANUP ───────────────────────────────────────────────────────────────────

def cleanup(img, mode):
    if mode == "Denoise":
        return cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
    elif mode == "Low Light":
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(2.0, (8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    elif mode == "Blur Reduction":
        kernel = np.array([[0, -0.5, 0], [-0.5, 3, -0.5], [0, -0.5, 0]])
        return cv2.filter2D(img, -1, kernel)
    elif mode == "Spot Smooth":
        return cv2.bilateralFilter(img, 9, 75, 75)
    return img


# ── HDR ───────────────────────────────────────────────────────────────────────

def hdr_fusion(img):
    low = cv2.convertScaleAbs(img, alpha=0.5)
    high = cv2.convertScaleAbs(img, alpha=1.5)
    mid = cv2.convertScaleAbs(img, alpha=1.0)
    blend = cv2.addWeighted(low, 0.25, high, 0.45, 0)
    return cv2.addWeighted(blend, 1.0, mid, 0.3, 0)


def dynamic_range_enhance(img):
    """Per-channel CLAHE for stronger local contrast."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


# ── BACKGROUND ────────────────────────────────────────────────────────────────

def remove_background(img, threshold=200):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    # morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    result = img.copy()
    result[mask == 0] = [255, 255, 255]
    return result


def replace_background(img, bg_color_hex, threshold=200):
    r = int(bg_color_hex[1:3], 16)
    g = int(bg_color_hex[3:5], 16)
    b = int(bg_color_hex[5:7], 16)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    result = np.full_like(img, [b, g, r])  # BGR
    result[mask > 0] = img[mask > 0]
    return result


# ── COMPRESSION ───────────────────────────────────────────────────────────────

def compress_image(img, quality, fmt):
    if fmt == "jpg":
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        ext = ".jpg"
    else:
        lvl = max(0, min(9, 9 - quality // 11))
        encode_param = [int(cv2.IMWRITE_PNG_COMPRESSION), lvl]
        ext = ".png"
    _, enc = cv2.imencode(ext, img, encode_param)
    size_kb = len(enc.tobytes()) / 1024
    result = cv2.imdecode(enc, 1)
    return result, size_kb, enc.tobytes()
