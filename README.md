# Veriscan — Image Forgery Detection Website

A real, trainable AI forgery-detection website (not an app) built on a
genuine forensic technique: **Error Level Analysis (ELA) + CNN**.

- **ELA**: re-compresses the uploaded image at a fixed JPEG quality and
  diffs it against the original. Untouched regions re-compress with a
  uniform, predictable error; forged/spliced regions were compressed at a
  different time/quality and stand out in the diff.
- **CNN**: a small convolutional network (`model.py`) is trained on ELA
  images of real vs. forged photos to classify them, with a Grad-CAM
  layer for visual explainability.
- **No random or hardcoded predictions anywhere** — `/predict` only works
  once you've trained real weights with `train.py`.

## Project layout
```
app.py            Flask backend (routes: / and /predict)
model.py          CNN architecture, ELA preprocessing, Grad-CAM
train.py          Trains the CNN on data/real & data/forged, saves weights
utils.py          File validation, heatmap overlay, base64 encoding
templates/        Website HTML
static/           CSS + JS for the website
models/           Trained weights land here (ela_forgery_cnn.h5)
data/real/        Put authentic training images here
data/forged/      Put forged/tampered training images here
```

## 1. Install
```bash
pip install -r requirements.txt
```

## 2. Add a labelled dataset
Put images in `data/real/` and `data/forged/`. Public options: CASIA
v2.0, the IEEE IFS-TC Image Forensics Challenge dataset, or your own
labelled set of genuine vs. edited photos/documents.

## 3. Train the model
```bash
python train.py
```
This saves `models/ela_forgery_cnn.h5` — the real weights the website
uses for inference.

## 4. Run the website
```bash
python app.py
```
Open **http://localhost:5000**, upload an image, and click **Analyze
image**. You'll get a verdict, a confidence score, and a Grad-CAM
heatmap showing which regions drove the decision.

## Notes
- Accuracy depends entirely on your training data — this ships no
  pretrained weights, since that would misrepresent the model as more
  "ready" than it is.
- Swap in your own architecture in `model.py` if you want to go beyond
  ELA (e.g. add a frequency-domain DCT branch) — `app.py` and the
  frontend don't need to change as long as `predict()` still returns a
  single sigmoid probability.
