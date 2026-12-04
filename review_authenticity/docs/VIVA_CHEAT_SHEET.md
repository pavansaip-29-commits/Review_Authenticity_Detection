# Viva Cheat Sheet: Customer Review Authenticity Detection

## 30-second summary
My project reads a product review and predicts whether it is **Genuine** or **Fake**. It is a **binary
classification** problem. I clean the text, add writing-style tokens, convert it to numbers with **TF-IDF**, and
classify it with **Multinomial Naive Bayes**. The interface is built with **Streamlit** in **Python**.

## How it works (7 steps)
1. **Data**: each row is a review; label `is_fake` (0 = genuine, 1 = fake).
2. **Preprocessing**: lowercase, remove symbols, mark emails/links.
3. **Style tokens**: many exclamation marks, ALL CAPS, very short/long, unverified purchase, 1 or 5 stars, no helpful votes.
4. **TF-IDF**: weights words (rare, informative words high; common words low).
5. **Training**: Naive Bayes learns P(word | fake) and P(word | genuine).
6. **Prediction**: multiply word probabilities with the prior; the bigger score wins.
7. **Evaluation + app**: 80/20 split; accuracy, precision, recall, F1, confusion matrix; Streamlit shows verdict, probability, red flags.

## Key formula
`P(Fake | words) ∝ P(Fake) × P(w1 | Fake) × P(w2 | Fake) × ...`

## Demo order (5 minutes)
1. `streamlit run app.py` (or open the browser demo link/file).
2. **Check a Review** -> *Load fake example* -> Analyse (probability, red flags, words).
3. *Load genuine example* -> Analyse. Then type your own review.
4. **Batch Prediction** -> sample dataset -> download CSV.
5. **Model Performance** -> metrics, confusion matrix, indicator words.
6. Briefly show `src/preprocess.py`, `src/train_model.py`, `src/predict.py`.

## Likely questions and answers
| Question | Answer |
|---|---|
| Why Naive Bayes? | Fast, good for sparse text, needs little data, easy to explain. |
| Why "naive"? | Assumes words are independent given the class. Not fully true, still works well. |
| What is TF-IDF? | Term Frequency x Inverse Document Frequency: weights words frequent in a review but rare overall. |
| What are style tokens? | Extra words like `manyexclaimtoken` added to capture writing style and metadata. |
| What is alpha? | Laplace smoothing, avoids zero probability for unseen words; tuned by 5-fold CV. |
| Why not only accuracy? | Fakes are the minority; precision, recall and F1 show how well fakes are caught. |
| Precision vs recall here? | Precision: of reviews flagged fake, how many are. Recall: of all fakes, how many were caught. My recall is lower, so some fakes slip through. |
| What is a confusion matrix? | Counts of TN, FP, FN, TP on the test set. |
| Why is the data synthetic? | No internet/dataset download was available; real Kaggle data can be loaded in the same format. |
| Limitations? | Synthetic data, text + simple metadata only, paid reviewers imitate genuine writing. |
| Improvements? | Real dataset, Logistic Regression/SVM comparison, reviewer history, timing, duplicate detection. |
| Is the result proof? | No. It is a probability, a screening aid. |
