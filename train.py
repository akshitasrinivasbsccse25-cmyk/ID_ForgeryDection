"""
train.py
--------
Trains the ELA + CNN forgery classifier on a real labelled dataset and
saves the weights that app.py loads for inference. No random / dummy
weights are ever shipped — you must run this once before the website can
predict, exactly like any real ML deployment.

Expected dataset layout:
    data/real/*.jpg      -> authentic, untampered images
    data/forged/*.jpg    -> tampered / forged images

Good public datasets for this task: CASIA v2.0, IEEE IFS-TC Image
Forensics Challenge, or your own labelled document/photo set.
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

from model import build_model, preprocess_for_model, IMG_SIZE

DATA_DIR = "data"
MODEL_OUT = "models/ela_forgery_cnn.h5"
EPOCHS = 20
BATCH_SIZE = 16

def load_dataset():
    X, y = [], []
    for label, folder in [(0, "real"), (1, "forged")]:
        folder_path = os.path.join(DATA_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        for fname in os.listdir(folder_path):
            fpath = os.path.join(folder_path, fname)
            try:
                img = Image.open(fpath)
                tensor = preprocess_for_model(img)[0]  # drop batch dim
                X.append(tensor)
                y.append(label)
            except Exception as e:
                print(f"Skipping {fpath}: {e}")

    if not X:
        raise RuntimeError(
            "No training images found. Populate data/real/ and data/forged/ "
            "with labelled images before running train.py."
        )
    return np.array(X, dtype="float32"), np.array(y, dtype="float32")

def main():
    print("Loading dataset...")
    X, y = load_dataset()
    print(f"Loaded {len(X)} images ({int(y.sum())} forged / {int((1 - y).sum())} real).")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = build_model()
    model.summary()

    callbacks = [
        __import__("tensorflow").keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        )
    ]

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
    )

    os.makedirs("models", exist_ok=True)
    model.save(MODEL_OUT)
    print(f"Saved trained model to {MODEL_OUT}")

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation accuracy: {val_acc * 100:.2f}%  |  loss: {val_loss:.4f}")

if __name__ == "__main__":
    main()
