"""
Stage 3: Train the classifier.

Two steps happen here, matching the TF-IDF -> Logistic Regression
explanation from before:

1. TfidfVectorizer converts each comment into a vector of word-importance
   scores (fit on TRAINING data only -- more on why below).
2. LogisticRegression learns weights for each word that predict toxicity.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

X_train = pd.read_csv("X_train.csv")["text"]
y_train = pd.read_csv("y_train.csv")["label"]

# max_features=3000: only keep the 3000 most informative words/phrases.
# This keeps the model fast and avoids fitting noise from one-off rare words.
# ngram_range=(1,2): consider single words AND two-word phrases (e.g. "piece of"
# alone is neutral, but "piece of ___" paired with certain words is a strong signal).
# stop_words="english": drop common filler words (the, is, a) automatically --
# this is the built-in version of the "the/and/is get near-zero weight" idea.
vectorizer = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    stop_words="english"
)

# IMPORTANT: fit_transform on TRAIN only. If we let the vectorizer "see"
# the test set's vocabulary too, we'd be leaking information the model
# shouldn't have at evaluation time -- the ML equivalent of grading
# an exam using the answer key you peeked at beforehand.
X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train_vec, y_train)

print("Model trained.")
print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")

# Save both the vectorizer and model -- we need both to make predictions later,
# since new text has to go through the SAME vectorizer to produce compatible vectors.
joblib.dump(vectorizer, "vectorizer.joblib")
joblib.dump(model, "model.joblib")
print("Saved vectorizer.joblib and model.joblib")
