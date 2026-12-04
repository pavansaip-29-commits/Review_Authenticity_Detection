"""Text cleaning and feature-building helpers for product reviews."""
import re
import pandas as pd

from src.config import TEXT_COLUMNS

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")
_CAPS_WORD = re.compile(r"\b[A-Z]{3,}\b")


def clean_text(text) -> str:
    """Lowercase, replace URLs/emails with tokens, strip symbols and digits."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL.sub(" urltoken ", text)
    text = _EMAIL.sub(" emailtoken ", text)
    text = _NON_ALPHA.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def style_tokens(row: dict) -> str:
    """Turn writing-style and metadata clues into special tokens.

    Fake reviews are often short, shouty, over-excited, from unverified
    buyers and use extreme ratings, so those clues are added as words.
    """
    raw = f"{row.get('review_title', '') or ''} {row.get('review_text', '') or ''}"
    toks = []
    if raw.count("!") >= 3:
        toks.append("manyexclaimtoken")
    if len(_CAPS_WORD.findall(raw)) >= 2:
        toks.append("allcapstoken")
    n_words = len(raw.split())
    if n_words < 15:
        toks.append("shortreviewtoken")
    if n_words > 45:
        toks.append("longreviewtoken")
    toks.append("verifiedtoken" if str(row.get("verified_purchase", "1")) in ("1", "1.0") else "unverifiedtoken")
    try:
        if int(float(row.get("rating", 3))) in (1, 5):
            toks.append("extremeratingtoken")
    except (TypeError, ValueError):
        pass
    try:
        if int(float(row.get("helpful_votes", 0))) == 0:
            toks.append("nohelpfultoken")
    except (TypeError, ValueError):
        pass
    return " ".join(toks)


def build_document(row: dict) -> str:
    parts = [clean_text(row.get(c, "")) for c in TEXT_COLUMNS]
    return (" ".join(p for p in parts if p) + " " + style_tokens(row)).strip()


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    for col, default in (("rating", 3), ("verified_purchase", 1), ("helpful_votes", 0)):
        if col not in df.columns:
            df[col] = default
    df["text"] = df.apply(lambda r: build_document(r.to_dict()), axis=1)
    return df
