"""Prediction system: load the trained model and score product reviews."""
import json
import re

import joblib
import numpy as np
import pandas as pd

from src.config import METRICS_PATH, MODEL_PATH
from src.preprocess import build_document, prepare_dataframe

# Human-readable red flags (rule-based hints shown next to the ML verdict)
RED_FLAG_PATTERNS = {
    "Over-the-top praise (best ever, perfect, life changing)": r"best .{0,20}ever|life changing|perfect in every way|flawless|a\+\+\+|exceeded all",
    "Repeated superlatives": r"\b(amazing|excellent|incredible|wow|highly)\b(\W+\1\b)+",
    "Direct sales push (buy now, must buy)": r"buy (it )?now|must buy|do not miss|everyone needs",
    "Mentions a discount / free product for the review": r"in exchange for|free (product|sample)|discount code|use code|promo",
    "Contains a link or promo code": r"www\.|http|\.com|code \w+",
    "Attacks the seller or recommends a competitor": r"scam|fraud|buy .{0,15}(competitor|instead)|another brand|other brand",
    "Extreme one-word emotion with no detail": r"\b(terrible|horrible|worst|garbage)\b.*\b(terrible|horrible|worst|garbage)\b",
}


class ReviewPredictor:
    def __init__(self, model_path=MODEL_PATH):
        self.model = joblib.load(model_path)
        self.vectorizer = self.model.named_steps["tfidf"]
        self.nb = self.model.named_steps["nb"]
        self.features = np.array(self.vectorizer.get_feature_names_out())

    def predict(self, review: dict) -> dict:
        doc = build_document(review)
        proba = self.model.predict_proba([doc])[0]
        fake_prob = float(proba[list(self.nb.classes_).index(1)])
        return {
            "label": "Fake" if fake_prob >= 0.5 else "Genuine",
            "fake_probability": fake_prob,
            "genuine_probability": 1 - fake_prob,
            "top_fake_words": self._top_words(doc, fake=True),
            "top_genuine_words": self._top_words(doc, fake=False),
            "red_flags": self.red_flags(review),
        }

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = prepare_dataframe(df)
        probs = self.model.predict_proba(prepared["text"])
        out = df.copy()
        out["fake_probability"] = probs[:, list(self.nb.classes_).index(1)].round(4)
        out["prediction"] = np.where(out["fake_probability"] >= 0.5, "Fake", "Genuine")
        return out

    def _top_words(self, doc: str, fake: bool, k: int = 8):
        """Words/tokens pushing the Naive Bayes decision most strongly."""
        vec = self.vectorizer.transform([doc])
        idx = vec.nonzero()[1]
        if len(idx) == 0:
            return []
        classes = list(self.nb.classes_)
        diff = (self.nb.feature_log_prob_[classes.index(1)]
                - self.nb.feature_log_prob_[classes.index(0)])
        scored = sorted(((self.features[i], float(diff[i] * vec[0, i])) for i in idx),
                        key=lambda t: t[1], reverse=fake)
        return [s for s in scored if (s[1] > 0) == fake][:k]

    @staticmethod
    def red_flags(review: dict) -> list:
        text = f"{review.get('review_title', '')} {review.get('review_text', '')}".lower()
        flags = [n for n, p in RED_FLAG_PATTERNS.items() if re.search(p, text)]
        raw = f"{review.get('review_title', '')} {review.get('review_text', '')}"
        if raw.count("!") >= 3:
            flags.append("Excessive exclamation marks")
        if len(re.findall(r"\b[A-Z]{3,}\b", raw)) >= 2:
            flags.append("Shouting in ALL CAPS")
        if len(raw.split()) < 15:
            flags.append("Very short review with little detail")
        if str(review.get("verified_purchase", "1")) in ("0", "0.0"):
            flags.append("Not a verified purchase")
        return flags


def load_metrics():
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
