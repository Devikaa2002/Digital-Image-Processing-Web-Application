"""
DIP Studio – FastAPI Backend
Run: uvicorn main:app --reload --port 8000
"""

import io
import base64
import traceback
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from utils import (
    brightness, contrast, gamma_correction, saturation, color_temperature,
    rotate, flip, resize_fixed, crop, straighten,
    apply_filter,
    artistic,
    cleanup,
    hdr_fusion, dynamic_range_enhance,
    remove_background, replace_background,
    compress_image,
)

app = FastAPI(title="DIP Studio API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def decode_image(file_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Cannot decode image")
    return img


def encode_image(img: np.ndarray, fmt: str = "jpeg") -> str:
    ext = ".jpg" if fmt in ("jpeg", "jpg") else ".png"
    _, buf = cv2.imencode(ext, img)
    b64 = base64.b64encode(buf.tobytes()).decode()
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64,{b64}"


def image_info(img: np.ndarray, original_bytes: int) -> dict:
    h, w = img.shape[:2]
    channels = img.shape[2] if len(img.shape) == 3 else 1
    return {
        "width": w, "height": h,
        "channels": channels,
        "size_kb": round(original_bytes / 1024, 2),
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"status": "DIP Studio API running"}


@app.post("/process")
async def process_image(
    file: UploadFile = File(...),
    tool: str = Form(...),
    params: str = Form("{}"),   # JSON string of parameters
):
    import json
    try:
        file_bytes = await file.read()
        img = decode_image(file_bytes)
        p = json.loads(params)

        output = img.copy()
        extra = {}

        # ── Adjustments
        if tool == "brightness":
            output = brightness(img, int(p.get("val", 20)))
        elif tool == "contrast":
            output = contrast(img, float(p.get("val", 1.2)))
        elif tool == "gamma":
            output = gamma_correction(img, float(p.get("gamma", 1.2)))
        elif tool == "saturation":
            output = saturation(img, float(p.get("scale", 1.2)))
        elif tool == "temperature":
            output = color_temperature(img, int(p.get("temp", 20)))

        # ── Transforms
        elif tool == "rotate":
            output = rotate(img, float(p.get("angle", 90)))
        elif tool == "flip":
            output = flip(img, int(p.get("mode", 1)))
        elif tool == "resize":
            output = resize_fixed(img, int(p.get("w", img.shape[1])), int(p.get("h", img.shape[0])))
        elif tool == "crop":
            output = crop(img,
                          int(p.get("x1", 0)), int(p.get("y1", 0)),
                          int(p.get("x2", img.shape[1])), int(p.get("y2", img.shape[0])))
        elif tool == "straighten":
            output = straighten(img, float(p.get("angle", 0)))

        # ── Filters
        elif tool == "filter":
            output = apply_filter(img, p.get("name", "Blur"))

        # ── Artistic
        elif tool == "artistic":
            output = artistic(img, p.get("mode", "Sketch"))

        # ── Cleanup
        elif tool == "cleanup":
            output = cleanup(img, p.get("mode", "Denoise"))

        # ── HDR
        elif tool == "hdr":
            sub = p.get("mode", "Fusion")
            output = dynamic_range_enhance(img) if sub == "Dynamic Range" else hdr_fusion(img)

        # ── Background
        elif tool == "bg_remove":
            thresh = int(p.get("threshold", 200))
            output = remove_background(img, thresh)
        elif tool == "bg_replace":
            thresh = int(p.get("threshold", 200))
            color = p.get("color", "#00ff00")
            output = replace_background(img, color, thresh)

        # ── Compression
        elif tool == "compress":
            q = int(p.get("quality", 60))
            fmt = p.get("fmt", "jpg")
            output, comp_size, _ = compress_image(img, q, fmt)
            extra["compressed_kb"] = round(comp_size, 2)
            extra["original_kb"] = round(len(file_bytes) / 1024, 2)
            reduction = (1 - comp_size / (len(file_bytes) / 1024)) * 100
            extra["reduction_pct"] = round(reduction, 1)

        else:
            raise HTTPException(400, f"Unknown tool: {tool}")

        return JSONResponse({
            "image": encode_image(output),
            "info": image_info(img, len(file_bytes)),
            **extra,
        })

    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, str(e))


@app.post("/histogram")
async def get_histogram(file: UploadFile = File(...)):
    """Return per-channel histogram data."""
    file_bytes = await file.read()
    img = decode_image(file_bytes)
    result = {}
    colors = {"blue": 0, "green": 1, "red": 2}
    for name, ch in colors.items():
        hist = cv2.calcHist([img], [ch], None, [64], [0, 256]).flatten()
        result[name] = hist.tolist()
    return JSONResponse(result)
