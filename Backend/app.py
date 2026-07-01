# app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import os
import numpy as np

app = Flask(__name__)
CORS(app)

# Paths (adjust if your filenames differ)
MODEL_PATH = "crop_disease_model.pkl"      # model file produced by train_model.py
ENCODER_PATH = "label_encoder.pkl"         # label encoder for disease names (LabelEncoder)
MAPPINGS_PATH = "label_mappings.pkl"       # optional: contains crop_mapping / disease_mapping

# Load model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run train_model.py first.")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Try to load label encoder (for disease) if available
label_encoder = None
if os.path.exists(ENCODER_PATH):
    with open(ENCODER_PATH, "rb") as f:
        try:
            label_encoder = pickle.load(f)
        except Exception:
            label_encoder = None

# Try to load optional mappings (e.g., crop mapping)
mappings = {}
if os.path.exists(MAPPINGS_PATH):
    with open(MAPPINGS_PATH, "rb") as f:
        try:
            mappings = pickle.load(f)
        except Exception:
            mappings = {}

print("✅ Model loaded. label_encoder:", type(label_encoder), "mappings keys:", list(mappings.keys()))


# Simple advice dictionary (extend this with real advice as you like)
ADVICE_MAP = {
    "Rice Blast": "Use Tricyclazole fungicide, avoid excess nitrogen; remove and destroy affected leaves.",
    "Bacterial Leaf Streak": "Use clean seed and crop rotation; apply recommended bactericides.",
    "Rust": "Apply recommended fungicides (e.g., Mancozeb) and avoid prolonged leaf wetness.",
    "Leaf Blight": "Remove infected debris, apply fungicides as per local guidelines.",
    "Leaf Spot": "Use copper sprays and avoid dense planting to improve airflow.",
    "Bollworm": "Monitor and use biological control / recommended insecticides.",
    "Wilt": "Improve drainage, remove infected plants, use resistant varieties.",
    "Healthy": "No disease predicted — continue regular monitoring and good practices."
}


def _get_value_case_insensitive(d: dict, *keys, required=True):
    """
    Given JSON dict d, try keys with different capitalizations.
    Return first found value or raise KeyError if required and not found.
    """
    for key in keys:
        # try exact
        if key in d:
            return d[key]
        # try lowercase / uppercase / capitalized
        kl = key.lower()
        if kl in d:
            return d[kl]
        ku = key.capitalize()
        if ku in d:
            return d[ku]
        kU = key.upper()
        if kU in d:
            return d[kU]
    if required:
        raise KeyError(f"Missing one of keys: {keys}")
    return None


@app.route("/")
def home():
    return jsonify({"message": "Crop Disease Detection API is running ✅"})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        print("📩 Received JSON:", data)

        # Read inputs case-insensitively
        try:
            temp = float(_get_value_case_insensitive(data, "temperature", "Temperature"))
            hum = float(_get_value_case_insensitive(data, "humidity", "Humidity"))
            rain = float(_get_value_case_insensitive(data, "rainfall", "Rainfall"))
        except KeyError as ke:
            return jsonify({"success": False, "error": f"Missing input: {str(ke)}"}), 400
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "temperature/humidity/rainfall must be numeric"}), 400

        # Crop is optional — read if provided
        crop = _get_value_case_insensitive(data, "crop", "Crop", required=False)
        print(f"Parsed inputs -> Temperature: {temp}, Humidity: {hum}, Rainfall: {rain}, Crop: {crop}")

        # Prepare input features according to model expectation
        n_features = getattr(model, "n_features_in_", None)
        # If model.n_features_in_ is present, we use that to decide if crop must be encoded
        if n_features is not None and n_features == 4:
            # model expects 4 features: try to encode crop using mappings if available
            crop_encoded = None
            if "crop_mapping" in mappings:
                crop_map = mappings["crop_mapping"]
                # crop_map assumed mapping index->category; convert to cat->index mapping
                # many saved mappings use {index: label}; we invert if needed
                if isinstance(list(crop_map.keys())[0], int):
                    inv = {v: k for k, v in crop_map.items()}
                    crop_encoded = inv.get(crop)
                else:
                    # if mapping already map label->index
                    crop_encoded = crop_map.get(crop)
            # fallback: try simple mapping for common crops
            if crop_encoded is None:
                simple_map = {"Rice": 0, "Wheat": 1, "Maize": 2, "Cotton": 3, "Soybean": 4, "Sugarcane": 5}
                crop_encoded = simple_map.get(crop)
            if crop_encoded is None:
                return jsonify({"success": False, "error": "Model expects a crop feature but crop encoding not found. Provide crop mapping or train model without crop feature."}), 400

            input_arr = np.array([[temp, hum, rain, int(crop_encoded)]], dtype=float)
        else:
            # model expects 3 features (Temperature, Humidity, Rainfall)
            input_arr = np.array([[temp, hum, rain]], dtype=float)

        # Prediction (encoded)
        pred_encoded = model.predict(input_arr)
        # Handle both array and single
        pred_enc = pred_encoded[0] if hasattr(pred_encoded, "__len__") else pred_encoded

        # Try to convert encoded prediction back to label using label_encoder if available
        pred_label = None
        if label_encoder is not None:
            try:
                # If label_encoder is a sklearn LabelEncoder
                pred_label = label_encoder.inverse_transform([int(pred_enc)])[0]
            except Exception:
                # If label_encoder is a dict mapping
                try:
                    if isinstance(label_encoder, dict):
                        pred_label = label_encoder.get(pred_enc, str(pred_enc))
                except Exception:
                    pred_label = str(pred_enc)
        else:
            pred_label = str(pred_enc)

        # Prediction confidence if available
        confidence = None
        try:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_arr)[0]
                # We need probability of predicted class
                # If label_encoder exists and maps classes to integers, find index
                # Otherwise, best-effort take max probability
                confidence = float(np.max(proba))
        except Exception:
            confidence = None

        # Advice lookup
        advice = ADVICE_MAP.get(pred_label, None)
        if advice is None:
            # try fuzzy lookup by simple lower-case matching
            for k in ADVICE_MAP.keys():
                if k.lower() in pred_label.lower() or pred_label.lower() in k.lower():
                    advice = ADVICE_MAP[k]
                    break
        if advice is None:
            advice = "No specific advice available. Please consult local agronomist/extension service."

        response = {
            "success": True,
            "predicted_disease": pred_label,
            "confidence": confidence,
            "advice": advice
        }

        print("✅ Prediction response:", response)
        return jsonify(response)

    except Exception as e:
        print("❌ Error in /predict:", str(e))
        return jsonify({"success": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
