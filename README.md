# DIP Studio — Digital Image Processing Web App

A full-stack web application for Digital Image Processing with 25+ operations,
built with FastAPI (backend) + vanilla HTML/CSS/JS (frontend).

## Project Structure

```
dip_studio/
├── backend/
│   ├── main.py          # FastAPI server
│   ├── utils.py         # All DIP processing functions (OpenCV)
│   └── requirements.txt
└── frontend/
    └── index.html       # Complete single-file frontend
```

---

## Requirements

- Python 3.9 or higher
- pip

---

## Setup & Run

### Step 1 — Install backend dependencies

```bash
cd backend
pip install -r requirements.txt
```

> On some systems use `pip3` instead of `pip`.

### Step 2 — Start the FastAPI backend

```bash
uvicorn main:app --reload --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Step 3 — Open the frontend

Just open `frontend/index.html` in your browser.
- Double-click the file, OR
- Drag it into Chrome/Firefox/Edge

> The frontend talks to `http://localhost:8000` by default.
> If you change the port, update the `const API = "..."` line at the top of index.html.

---

## Features

| Category       | Tools                                                              |
|----------------|--------------------------------------------------------------------|
| Adjustments    | Brightness, Contrast, Gamma Correction, Saturation, Color Temp    |
| Transforms     | Rotate, Flip, Resize, Crop, Straighten                             |
| Filters        | Blur, Motion Blur, Sharpen, Grayscale, Sepia, Vintage, Emboss      |
| Artistic       | Sketch, Pencil Sketch, Cartoon, Glow, Edge Art                     |
| Cleanup        | Denoise (NLM), Low Light (CLAHE), Blur Reduce, Spot Smooth         |
| HDR            | HDR Fusion, Dynamic Range Enhancement                              |
| Background     | Remove Background, Replace Background (with color picker)          |
| Compression    | JPEG/PNG compression with size stats                               |

### UI Features
- Split / Original / Edited view modes
- RGB histogram (per-channel)
- Edit history with one-click revert
- Drag-and-drop upload
- Download edited image
- Image info panel (resolution, size, channels)
- Compression stats (original vs. compressed KB)

---

## API Endpoints

```
POST /process       — Apply a DIP tool to an uploaded image
POST /histogram     — Get RGB histogram data
GET  /              — Health check
```

### Example API call (curl)

```bash
curl -X POST http://localhost:8000/process \
  -F "file=@photo.jpg" \
  -F "tool=brightness" \
  -F 'params={"val": 40}'
```

---

## Troubleshooting

**CORS error in browser?**
The backend has `allow_origins=["*"]` so this should not happen.
If it does, make sure the backend is running at port 8000.

**`cv2` not found?**
```bash
pip install opencv-python
```

**Port already in use?**
```bash
uvicorn main:app --reload --port 8001
```
Then change `const API = "http://localhost:8001"` in index.html.

---

## DIP Algorithms Used

- `cv2.convertScaleAbs` — brightness / contrast
- `cv2.LUT` — gamma correction lookup table
- `cv2.COLOR_BGR2HSV` — saturation in HSV space
- `cv2.warpAffine` — affine rotation / flip
- `cv2.GaussianBlur`, `cv2.filter2D` — spatial filtering
- `cv2.adaptiveThreshold` + `cv2.bilateralFilter` — cartoon effect
- `cv2.fastNlMeansDenoisingColored` — NLM denoise
- `cv2.createCLAHE` — adaptive histogram equalization (CLAHE)
- `cv2.calcHist` — histogram computation
- `cv2.morphologyEx` — mask cleanup for background removal
- `cv2.imencode` / `cv2.imdecode` — compression simulation
