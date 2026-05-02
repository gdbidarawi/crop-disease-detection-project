"""
app/app.py
----------
Flask REST API server for crop disease prediction.

Endpoints
---------
GET  /              → HTML web UI
GET  /health        → {"status": "ok", "model_loaded": true}
GET  /classes       → list of disease class names
POST /predict       → multipart/form-data with field "file" → JSON prediction
"""

import os
import io
import json
import time
import logging
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image

# ── Setup ─────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)   # allow cross-origin requests (mobile clients, etc.)

# ── Configuration ─────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
MODEL_PATH  = BASE_DIR / "model" / "model.h5"
LABELS_PATH = BASE_DIR / "model" / "labels.json"
IMAGE_SIZE  = (224, 224)
MAX_CONTENT_LENGTH = 16 * 1024 * 1024   # 16 MB upload limit
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# ── Model state ───────────────────────────────────────────────────────────────
_model       = None
_class_names = {}   # {index: name}


def load_model():
    """Load the Keras model and class labels into memory (done once at startup)."""
    global _model, _class_names

    if not MODEL_PATH.exists():
        logger.warning(f"Model file not found: {MODEL_PATH}. Run train.py first.")
        return False

    if not LABELS_PATH.exists():
        logger.warning(f"Labels file not found: {LABELS_PATH}.")
        return False

    try:
        import tensorflow as tf
        logger.info(f"Loading model from {MODEL_PATH} …")
        _model = tf.keras.models.load_model(str(MODEL_PATH))
        logger.info("Model loaded successfully.")

        with open(LABELS_PATH) as f:
            raw = json.load(f)
            _class_names = {int(k): v for k, v in raw.items()}
        logger.info(f"Classes loaded: {list(_class_names.values())}")
        return True
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return False


# ── Helpers ───────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """Load image bytes → normalised numpy array (1, 224, 224, 3)."""
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize(IMAGE_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict(image_array: np.ndarray) -> dict:
    """Run inference and return structured prediction dict."""
    probs     = _model.predict(image_array, verbose=0)[0]   # shape (num_classes,)
    top_idx   = int(np.argmax(probs))
    top_label = _class_names.get(top_idx, f"class_{top_idx}")
    top_conf  = float(probs[top_idx])

    # Top-5 predictions
    top5_idx   = np.argsort(probs)[::-1][:5]
    top5       = [
        {"class": _class_names.get(int(i), f"class_{i}"), "confidence": float(probs[i])}
        for i in top5_idx
    ]

    # All class probabilities
    all_preds = {
        _class_names.get(i, f"class_{i}"): float(p)
        for i, p in enumerate(probs)
    }

    return {
        "prediction":    top_label,
        "confidence":    round(top_conf, 4),
        "top5":          top5,
        "all_predictions": all_preds,
    }


# ── Disease information lookup ─────────────────────────────────────────────────
DISEASE_INFO = {
    "Healthy": {
        "description": "The plant appears healthy with no visible disease symptoms.",
        "treatment": "Continue regular care and monitoring.",
        "severity": "none",
    },
    "TomatoBlight": {
        "description": "Tomato blight is a fungal disease affecting leaves, stems, and fruit.",
        "treatment": "Apply copper-based fungicide. Remove infected tissue. Improve air circulation.",
        "severity": "high",
    },
    "CornRust": {
        "description": "Corn rust is a fungal infection causing orange/brown pustules on leaves.",
        "treatment": "Apply triazole fungicide. Use resistant varieties in future seasons.",
        "severity": "medium",
    },
    # Add more diseases here as your dataset grows
}

def get_disease_info(class_name: str) -> dict:
    return DISEASE_INFO.get(class_name, {
        "description": "Information not available for this disease.",
        "treatment": "Consult an agricultural extension officer.",
        "severity": "unknown",
    })


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main web UI."""
    return render_template("index.html")


@app.route("/health")
def health():
    """Server health check."""
    return jsonify({
        "status":       "ok",
        "model_loaded": _model is not None,
        "num_classes":  len(_class_names),
        "classes":      list(_class_names.values()),
    })


@app.route("/classes")
def classes():
    """Return list of all disease classes the model can detect."""
    return jsonify({
        "classes": list(_class_names.values()),
        "count":   len(_class_names),
    })


@app.route("/predict", methods=["POST"])
def predict_route():
    """
    POST /predict
    -------------
    Body: multipart/form-data with field "file" (image).

    Returns JSON:
    {
        "success": true,
        "prediction": "TomatoBlight",
        "confidence": 0.94,
        "top5": [...],
        "all_predictions": {...},
        "disease_info": {...},
        "inference_ms": 42
    }
    """
    # ── Validate request ──────────────────────────────────────────────────────
    if _model is None:
        return jsonify({"success": False, "error": "Model not loaded. Run train.py first."}), 503

    if "file" not in request.files:
        return jsonify({"success": False, "error": "No file field in request."}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"success": False, "error": "Empty filename."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    # ── Read & preprocess ─────────────────────────────────────────────────────
    try:
        file_bytes = file.read()
        image_array = preprocess_image(file_bytes)
    except Exception as e:
        logger.error(f"Image preprocessing failed: {e}")
        return jsonify({"success": False, "error": f"Could not process image: {str(e)}"}), 400

    # ── Inference ─────────────────────────────────────────────────────────────
    try:
        t0     = time.time()
        result = predict(image_array)
        ms     = round((time.time() - t0) * 1000, 1)
    except Exception as e:
        logger.error(f"Inference failed: {e}")
        return jsonify({"success": False, "error": f"Inference failed: {str(e)}"}), 500

    # ── Build response ────────────────────────────────────────────────────────
    info = get_disease_info(result["prediction"])

    response = {
        "success":         True,
        "prediction":      result["prediction"],
        "confidence":      result["confidence"],
        "top5":            result["top5"],
        "all_predictions": result["all_predictions"],
        "disease_info":    info,
        "inference_ms":    ms,
    }

    logger.info(
        f"Prediction: {result['prediction']} ({result['confidence']:.2%}) in {ms} ms"
    )
    return jsonify(response)


# ── Error handlers ────────────────────────────────────────────────────────────

@app.errorhandler(413)
def too_large(e):
    return jsonify({"success": False, "error": "File too large (max 16 MB)."}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({"success": False, "error": "Endpoint not found."}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"success": False, "error": "Internal server error."}), 500


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    load_model()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    logger.info(f"Starting server on http://0.0.0.0:{port} (debug={debug})")
    app.run(host="0.0.0.0", port=port, debug=debug)
