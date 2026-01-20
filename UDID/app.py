import pickle
import pandas as pd
from flask import Flask, request, jsonify
import logging
import os
import traceback

# IMPORTANT: import class before loading pickle
from models.streamlined_model_class import StreamlinedMigrationModel

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "migration_model_streamlined_v2.pkl")

# Load model
with open(MODEL_PATH, "rb") as f:
    package = pickle.load(f)

model = package["model"]
metadata = package["metadata"]
REQUIRED_FEATURES = metadata["data_requirements"]["required_features"]

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": metadata["model_type"],
        "version": metadata["version"]
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload = request.get_json()
        if payload is None:
            return jsonify({"error": "Invalid JSON"}), 400

        # Accept single or batch
        if isinstance(payload, dict):
            df = pd.DataFrame([payload])
        elif isinstance(payload, list):
            df = pd.DataFrame(payload)
        else:
            return jsonify({"error": "JSON must be object or list"}), 400

        missing = [f for f in REQUIRED_FEATURES if f not in df.columns]
        if missing:
            return jsonify({
                "error": "Missing required features",
                "missing": missing,
                "required": REQUIRED_FEATURES
            }), 400

        predictions = model.predict(df)

        return jsonify({
            "success": True,
            "count": len(df),
            "predictions": predictions
        })

    except Exception:
        logging.error(traceback.format_exc())
        return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
