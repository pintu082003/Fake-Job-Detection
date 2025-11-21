# api/api.py
# simple flask api to check job description real or fake

from flask import Flask, request, jsonify
from flask_cors import CORS
from joblib import load
from pathlib import Path
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.utils import clean_text_simple


# load trained model
MODEL_FILE = Path("models/fakejob_pipeline.joblib")
pipe = load(MODEL_FILE)

app = Flask(__name__)
CORS(app)

@app.route("/")
def home():
    return "✅ Fake Job Detection API is running!"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Please provide job description"}), 400
    text = data["text"]
    clean_text = clean_text_simple(text)
    pred = pipe.predict([clean_text])[0]
    label = "Fake Job" if pred == 1 else "Real Job"
    return jsonify({"prediction": label})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
