import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image

app = FastAPI(title="Skin Prediction Service")

# Files sit next to app.py, so this works from any terminal location
BASE_DIR = Path(__file__).parent

model = tf.keras.models.load_model(BASE_DIR / "skin_model.keras")
with open(BASE_DIR / "class_names.json") as f:
    class_indices = json.load(f)
labels = {v: k for k, v in class_indices.items()}

# Image size is read from the model, so it always matches training
_, H, W, _ = model.input_shape

# Must match training. True if you used rescale=1./255 in your generators.
RESCALE = True


def preprocess(img_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((W, H))
    x = np.array(img, dtype="float32")
    if RESCALE:
        x = x / 255.0
    return np.expand_dims(x, axis=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file")

    x = preprocess(await file.read())
    preds = model.predict(x, verbose=0)[0]

    if preds.shape[0] == 1:  # binary: single sigmoid output
        p = float(preds[0])
        probs = {labels[0]: 1 - p, labels[1]: p}
    else:                    # multi-class: softmax
        probs = {labels[i]: float(v) for i, v in enumerate(preds)}

    top = max(probs, key=probs.get)
    return {
        "prediction": top,
        "confidence": round(probs[top], 4),
        "probabilities": {k: round(v, 4) for k, v in probs.items()},
        "disclaimer": "Not a medical diagnosis. Consult a dermatologist.",
    }