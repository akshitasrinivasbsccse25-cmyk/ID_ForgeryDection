"""
utils.py
--------
Small helpers shared by app.py and train.py: file-type checks, turning a
Grad-CAM heatmap into a colour overlay on the original image, and encoding
images to base64 so the frontend can render them without extra file routes.
"""

import base64
import io

import numpy as np
from PIL import Image

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "webp"}

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def _jet(value: float):
    """Tiny hand-rolled 'jet' colormap (avoids a matplotlib dependency)."""
    r = np.clip(1.5 - abs(4 * value - 3), 0, 1)
    g = np.clip(1.5 - abs(4 * value - 2), 0, 1)
    b = np.clip(1.5 - abs(4 * value - 1), 0, 1)
    return r, g, b

def overlay_heatmap(original: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a 0-1 Grad-CAM heatmap over the original image as a colour overlay."""
    original = original.convert("RGB")
    w, h = original.size

    r, g, b = _jet(heatmap)
    color = np.stack([r, g, b], axis=-1) * 255.0
    heat_img = Image.fromarray(color.astype("uint8")).resize((w, h))

    base = np.asarray(original, dtype="float32")
    heat = np.asarray(heat_img, dtype="float32")
    blended = base * (1 - alpha) + heat * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype("uint8"))

def image_to_base64(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"
