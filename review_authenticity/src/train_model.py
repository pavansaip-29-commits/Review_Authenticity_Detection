"""Train the Naive Bayes fake-review classifier.

Run:  python -m src.train_model
      python -m src.train_model --data path/to/your.csv
"""
import argparse
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.config import (DATA_PATH, METRICS_PATH, MODEL_PATH, RANDOM_STATE,
                        TARGET_COLUMN)
from src.preprocess import prepare_dataframe


def build_pipeline() -> Pipeline:
    """TF-IDF features -> Multinomial Naive Bayes."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                  min_df=2, max_df=0.9, sublinear_tf=True)),
        ("nb", MultinomialNB()),
    ])


def train(data_path=DATA_PATH, test_size=0.2, verbose=True) -> dict:
    df = pd.read_csv(data_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"CSV must contain a '{TARGET_COLUMN}' column (0 = genuine, 1 = fake).")
    df = prepare_dataframe(df)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df[TARGET_COLUMN].astype(int), test_size=test_size,
        stratify=df[TARGET_COLUMN], random_state=RANDOM_STATE)

    # Tune the Laplace-smoothing parameter (alpha) with 5-fold cross validation
    grid = GridSearchCV(
        build_pipeline(),
        param_grid={"nb__alpha": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0]},
        scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1)
    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    y_pred = model.predict(X_test)
    metrics = {
        "best_alpha": grid.best_params_["nb__alpha"],
        "cv_f1": round(grid.best_score_, 4),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "n_features": int(len(model.named_steps["tfidf"].vocabulary_)),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    if verbose:
        print("Best alpha :", metrics["best_alpha"])
        print(classification_report(y_test, y_pred, target_names=["Genuine", "Fake"]))
        print("Confusion matrix [[TN FP] [FN TP]]:", metrics["confusion_matrix"])
        print(f"Model saved to {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train fake job posting classifier")
    ap.add_argument("--data", default=str(DATA_PATH), help="Path to training CSV")
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()
    train(args.data, args.test_size)
