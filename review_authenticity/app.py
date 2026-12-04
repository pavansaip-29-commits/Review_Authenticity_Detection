"""Streamlit interface for Customer Review Authenticity Detection (Naive Bayes).

Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st

from src.config import DATA_PATH, MODEL_PATH
from src.predict import ReviewPredictor, load_metrics
from src.train_model import train

st.set_page_config(page_title="Review Authenticity Detector", page_icon="🛒", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def get_predictor():
    if not MODEL_PATH.exists():
        train(verbose=False)
    return ReviewPredictor()


EXAMPLES = {
    "Genuine review": dict(
        category="Headphones", rating=4, title="Good but not perfect",
        text="I have been using these for three weeks now. The battery life is really good and the fit "
             "is comfortable. The bluetooth range could be better, it drops through walls. Overall decent value.",
        verified=True, votes=5),
    "Fake review": dict(
        category="Headphones", rating=5, title="BEST EVER!!!",
        text="BEST headphones EVER!!! Highly recommend to everyone! Five stars! Amazing quality and "
             "great seller. Must buy now!!!",
        verified=False, votes=0),
}


def set_example(name):
    for k, v in EXAMPLES[name].items():
        st.session_state[f"r_{k}"] = v


def show_result(res):
    fake = res["label"] == "Fake"
    c1, c2 = st.columns([1, 2])
    with c1:
        (st.error if fake else st.success)("🚨 **LIKELY FAKE**" if fake else "✅ **LIKELY GENUINE**")
        st.metric("Fake probability", f"{res['fake_probability']:.1%}")
        st.progress(min(max(res["fake_probability"], 0.0), 1.0))
    with c2:
        st.markdown("**Red flags detected**")
        for f in res["red_flags"] or ["None of the common fake-review patterns were found."]:
            st.markdown(f"- ⚠️ {f}")
    a, b = st.columns(2)
    for col, title, key, sign in ((a, "Words pushing toward FAKE", "top_fake_words", 1),
                                  (b, "Words pushing toward GENUINE", "top_genuine_words", -1)):
        col.markdown(f"**{title}**")
        if res[key]:
            col.dataframe(pd.DataFrame([(w, abs(s)) for w, s in res[key]], columns=["word", "score"]),
                          hide_index=True, use_container_width=True)
        else:
            col.caption("No strong indicators.")


def page_single():
    st.header("🔍 Check a Review")
    st.write("Paste a product review and the Naive Bayes model will estimate whether it is fake.")
    b1, b2, _ = st.columns([1, 1, 4])
    b1.button("Load genuine example", on_click=set_example, args=("Genuine review",))
    b2.button("Load fake example", on_click=set_example, args=("Fake review",))
    with st.form("review_form"):
        title = st.text_input("Review title", key="r_title")
        text = st.text_area("Review text *", key="r_text", height=150)
        c1, c2, c3, c4 = st.columns(4)
        category = c1.selectbox("Product category", ["Headphones", "Blender", "Backpack", "Running Shoes",
                                "Coffee Maker", "Phone Case", "Yoga Mat", "Desk Lamp", "Water Bottle",
                                "Bluetooth Speaker"], key="r_category")
        rating = c2.slider("Star rating", 1, 5, 5, key="r_rating")
        votes = c3.number_input("Helpful votes", 0, 1000, 0, key="r_votes")
        verified = c4.checkbox("Verified purchase", value=True, key="r_verified")
        go = st.form_submit_button("Analyse review", type="primary")
    if go:
        if not text.strip():
            st.warning("Please enter the review text.")
            return
        show_result(get_predictor().predict(dict(
            review_title=title, review_text=text, product_category=category, rating=rating,
            helpful_votes=votes, verified_purchase=int(verified))))


def page_batch():
    st.header("📂 Batch Prediction (CSV)")
    st.write("Upload a CSV with `review_title`, `review_text`, `product_category`, `rating`, "
             "`verified_purchase`, `helpful_votes`.")
    file = st.file_uploader("Upload CSV", type="csv")
    use_sample = st.checkbox("Use the bundled sample dataset instead")
    df = pd.read_csv(file) if file is not None else (
        pd.read_csv(DATA_PATH).drop(columns=["is_fake"], errors="ignore").head(100) if use_sample else None)
    if df is not None:
        out = get_predictor().predict_dataframe(df)
        n = int((out["prediction"] == "Fake").sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Reviews", len(out)); m2.metric("Flagged fake", n); m3.metric("Flagged genuine", len(out) - n)
        st.dataframe(out, use_container_width=True)
        st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")


def page_performance():
    st.header("📊 Model Performance")
    m = load_metrics()
    if not m:
        st.info("No metrics yet. Train the model first.")
        return
    c = st.columns(4)
    for col, k in zip(c, ("accuracy", "precision", "recall", "f1")):
        col.metric(k.capitalize() if k != "f1" else "F1-score", f"{m[k]:.2%}")
    st.caption(f"Best alpha = {m['best_alpha']} | CV F1 = {m['cv_f1']} | train = {m['train_size']} / "
               f"test = {m['test_size']} | vocabulary = {m['n_features']} terms")
    st.markdown("**Confusion matrix (test set)**")
    st.dataframe(pd.DataFrame(m["confusion_matrix"], index=["Actual Genuine", "Actual Fake"],
                              columns=["Predicted Genuine", "Predicted Fake"]))
    p = get_predictor(); cl = list(p.nb.classes_)
    diff = p.nb.feature_log_prob_[cl.index(1)] - p.nb.feature_log_prob_[cl.index(0)]
    order = np.argsort(diff)
    a, b = st.columns(2)
    a.write("Strongest FAKE indicators")
    a.dataframe(pd.DataFrame({"word": p.features[order[::-1][:15]], "log-ratio": diff[order[::-1][:15]].round(2)}),
                hide_index=True, use_container_width=True)
    b.write("Strongest GENUINE indicators")
    b.dataframe(pd.DataFrame({"word": p.features[order[:15]], "log-ratio": diff[order[:15]].round(2)}),
                hide_index=True, use_container_width=True)


def page_train():
    st.header("🛠️ Train / Retrain Model")
    st.write("Retrain on the sample data or your own CSV with an `is_fake` column (0 = genuine, 1 = fake), "
             "for example a Kaggle fake-reviews dataset.")
    file = st.file_uploader("Training CSV (optional)", type="csv")
    if st.button("Train model", type="primary"):
        path = DATA_PATH
        if file is not None:
            path = DATA_PATH.parent / "uploaded_training.csv"
            path.write_bytes(file.getvalue())
        with st.spinner("Training..."):
            try:
                m = train(path, verbose=False)
            except Exception as e:  # noqa: BLE001
                st.error(f"Training failed: {e}")
                return
        get_predictor.clear()
        st.success(f"Done! Accuracy {m['accuracy']:.2%}, F1 {m['f1']:.2%}.")


def page_about():
    st.header("ℹ️ About")
    st.markdown("""
**Customer Review Authenticity Detection** is a binary text-classification project.

**Pipeline:** clean review text -> add style tokens (many exclamation marks, ALL CAPS, very short,
unverified purchase, extreme rating, no helpful votes) -> TF-IDF (1-2 grams) -> **Multinomial Naive Bayes**
(smoothing `alpha` tuned by 5-fold cross validation).

**Limitations:** the bundled dataset is synthetic, text and simple metadata only, and paid reviewers can
imitate genuine writing. Treat the result as a screening aid, not proof.
""")


st.sidebar.title("🛒 Review Authenticity")
page = st.sidebar.radio("Navigate", ["Check a Review", "Batch Prediction", "Model Performance", "Train Model", "About"])
{"Check a Review": page_single, "Batch Prediction": page_batch, "Model Performance": page_performance,
 "Train Model": page_train, "About": page_about}[page]()
