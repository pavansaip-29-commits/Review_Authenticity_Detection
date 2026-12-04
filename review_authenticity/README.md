# Customer Review Authenticity Detection (Naive Bayes + Streamlit)

A machine-learning web app that identifies potentially **fake product reviews**.

| Item | Choice |
|------|--------|
| ML task | Binary classification (0 = genuine, 1 = fake) |
| Model | Multinomial Naive Bayes on TF-IDF (1-2 grams) + writing-style tokens, alpha tuned with 5-fold CV |
| Language | Python 3.9+ |
| Interface | Streamlit (plus a standalone browser demo) |

## Project structure
```
review_authenticity/
├── app.py                         # Streamlit interface (5 pages)
├── requirements.txt
├── README.md
├── web_demo/review_authenticity_detector.html  # browser demo, double-click to open
├── docs/
│   ├── Review_Authenticity_Presentation.pptx   # 11 slides with speaker notes
│   └── VIVA_CHEAT_SHEET.md
├── data/sample_reviews.csv        # 1,245 synthetic reviews (genuine + fake)
├── models/
│   ├── review_nb_model.joblib     # pre-trained model
│   └── metrics.json
└── src/
    ├── config.py  preprocess.py  generate_sample_data.py
    ├── train_model.py  predict.py
```

## Step-by-step installation
1. **Install Python 3.9+** from https://www.python.org/downloads/ (Windows: tick "Add Python to PATH"). Check: `python --version`.
2. **Unzip** and open a terminal inside the `review_authenticity` folder: `cd review_authenticity`
3. **Create a virtual environment** (recommended)
   - Windows: `python -m venv venv` then `venv\Scripts\activate`
   - macOS / Linux: `python3 -m venv venv` then `source venv/bin/activate`
4. **Install dependencies**: `pip install -r requirements.txt`
5. **(Optional) Re-train**: `python -m src.train_model` (a trained model is included)
6. **Run the app**: `streamlit run app.py` -> opens http://localhost:8501

> Run commands from the project root (the folder containing `app.py`).

## Using the app
- **Check a Review**: paste a review (or load an example) -> verdict, fake probability, red flags, influential words.
- **Batch Prediction**: upload a CSV (`review_title`, `review_text`, `product_category`, `rating`, `verified_purchase`, `helpful_votes`) and download predictions.
- **Model Performance**: accuracy, precision, recall, F1, confusion matrix, top indicator words.
- **Train Model**: retrain on the sample data or your own CSV with an `is_fake` column.

## Using a real dataset (recommended for final submission)
The sample data is **synthetic**. For realistic results use a real fake-review dataset (for example the Kaggle
"Fake Reviews Dataset"), convert it to the columns above with an `is_fake` label (0 genuine, 1 fake), and run
`python -m src.train_model --data path/to/file.csv` or upload it on the **Train Model** page. If your file has only
text, the model still works: missing rating / verified / votes columns get neutral defaults.

## How it works
1. Clean text (lowercase, remove symbols, mark emails/links).
2. Add **style tokens**: many exclamation marks, ALL CAPS words, very short/long, unverified purchase, extreme rating, no helpful votes.
3. TF-IDF converts text to weighted numbers.
4. Multinomial Naive Bayes compares `P(fake) x prod P(word | fake)` with the genuine score.
5. A rule-based layer lists human-readable red flags (over-the-top praise, sales push, promo codes, competitor attacks...).

## Troubleshooting
| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: src` | Run from the project root; use `python -m src.train_model` |
| `streamlit` not found | Activate the virtual environment and re-run `pip install -r requirements.txt` |
| Model file missing | Run `python -m src.train_model` (the app also trains automatically) |
| Port in use | `streamlit run app.py --server.port 8502` |

## Disclaimer
Educational screening tool. Results are probabilities, not proof that a review is fake.
