from joblib import load
from pathlib import Path
from utils import clean_text_simple

MODEL_FILE = Path("models/fakejob_pipeline.joblib")

def predict_job(text):
    pipe = load(MODEL_FILE)
    clean_text = clean_text_simple(text)
    pred = pipe.predict([clean_text])[0]
    return "Fake Job" if pred == 1 else "Real Job"

if __name__ == "__main__":
    print("Model loaded, ready to test!")
    samples = [
        "We are looking for software engineers with 2 years of experience. Salary and benefits provided.",
        "Urgent opening!!! Pay ₹2000 registration fee and get job immediately. No skills required.",
    ]
    for s in samples:
        print("\nDescription:", s)
        print("Prediction:", predict_job(s))
