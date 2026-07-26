"""
app.py
------
Flask website backend. Serves the frontend (templates/index.html) and a
single /predict endpoint that runs REAL inference with the trained
ELA + CNN model (models/ela_forgery_cnn.h5) — no random or hardcoded
results. Also returns a Grad-CAM heatmap so the frontend can highlight the
image regions that drove the prediction.
"""

import os
import time

from flask import Flask, request, jsonify, render_template
from PIL import Image
import tensorflow as tf

from model import preprocess_for_model, grad_cam
from utils import allowed_file, overlay_heatmap, image_to_base64

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit

MODEL_PATH = "models/ela_forgery_cnn.h5"
model = None
MODEL_READY = False

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    MODEL_READY = True
    print("Loaded trained model:", MODEL_PATH)
except Exception as e:
    print(f"WARNING: could not load {MODEL_PATH} ({e}). "
          f"Run train.py first — /predict will 503 until real weights exist.")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """Runs the real ELA -> CNN -> Grad-CAM pipeline on the uploaded image."""
    if not MODEL_READY:
        return jsonify({"error": "Model not trained yet. Run train.py first."}), 503

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Unsupported file type"}), 400

    start = time.time()

    original = Image.open(file.stream)
    tensor = preprocess_for_model(original)

    # ---- real forward pass through the trained CNN ----
    prob_forged = float(model.predict(tensor, verbose=0)[0][0])

    if prob_forged >= 0.5:
        prediction, confidence = "Forged", prob_forged * 100
    else:
        prediction, confidence = "Authentic", (1 - prob_forged) * 100

    # ---- Grad-CAM explainability heatmap ----
    try:
        heatmap = grad_cam(model, tensor)
        overlay = overlay_heatmap(original, heatmap)
        heatmap_b64 = image_to_base64(overlay)
    except Exception as e:
        print("Grad-CAM failed:", e)
        heatmap_b64 = ""

    elapsed = time.time() - start

    return jsonify({
        "prediction": prediction,
        "confidence": f"{confidence:.2f}",
        "raw_score": round(prob_forged, 4),
        "processing_time": f"{elapsed:.2f}s",
        "heatmap": heatmap_b64,
    })

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
