import pandas as pd
from pathlib import Path
from joblib import dump
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from utils import clean_text_simple


# dataset and model path
DATA_PATH = Path("data/raw/fake_job_postings.csv")
MODEL_PATH = Path("models/fakejob_pipeline.joblib")


def load_data():
    """Load CSV and prepare main text column."""
    print(f"[INFO] Reading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Ensure required columns exist
    needed_cols = ["title", "company_profile", "description",
                   "requirements", "benefits", "fraudulent"]
    for col in needed_cols:
        if col not in df.columns:
            df[col] = ""

    # Merge multiple fields into one text
    full_text = (
        df["title"].fillna("") + " "
        + df["company_profile"].fillna("") + " "
        + df["description"].fillna("") + " "
        + df["requirements"].fillna("") + " "
        + df["benefits"].fillna("")
    )

    df["text"] = full_text

    # remove empty rows
    df = df[df["text"].str.strip() != ""].copy()

    # clean text using our function
    df["clean_text"] = df["text"].apply(clean_text_simple)

    # label column (0 or 1)
    df["label"] = df["fraudulent"].fillna(0).astype(int)

    return df


def train_model():
    """Train ML model and save the pipeline."""
    df = load_data()

    X = df["clean_text"]
    y = df["label"]

    # split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=10, stratify=y
    )

    # build ML pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=6000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("logreg", LogisticRegression(
            max_iter=300,
            class_weight="balanced"
        ))
    ])

    print("[INFO] Training model...")
    model.fit(X_train, y_train)

    # predictions
    preds = model.predict(X_test)

    print("\n------ MODEL RESULTS ------")
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print("\nClassification Report:\n", classification_report(y_test, preds))

    # create folder if needed
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # save model
    dump(model, MODEL_PATH)
    print(f"[INFO] Model saved successfully at: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()

