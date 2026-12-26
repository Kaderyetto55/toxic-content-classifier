"""
Stage 4: Evaluate on the held-out test set.

We look at more than just "accuracy" because accuracy alone can be
misleading -- especially in moderation contexts.

Real-life analogy: if only 1% of content is actually toxic, a model
that predicts "not toxic" for EVERYTHING would score 99% accuracy
while catching zero real violations. That's why we look at:

- Precision: of the comments we FLAGGED as toxic, how many really were?
  (Low precision = you're wrongly flagging innocent users -- angry users,
  appeals, reputational risk.)
- Recall: of all the ACTUALLY toxic comments, how many did we catch?
  (Low recall = real violations are slipping through -- the scarier
  failure mode in a safety context.)
- F1: a single balanced score combining both.

Which one matters more depends on the product's risk tolerance --
a big part of real T&S work is deciding that tradeoff deliberately,
not accidentally.
"""
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix

X_test = pd.read_csv("X_test.csv")["text"]
y_test = pd.read_csv("y_test.csv")["label"]

vectorizer = joblib.load("vectorizer.joblib")
model = joblib.load("model.joblib")

X_test_vec = vectorizer.transform(X_test)  # transform only -- never re-fit on test data
y_pred = model.predict(X_test_vec)

print("=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=["Not Toxic", "Toxic"]))

print("=== Confusion Matrix ===")
cm = confusion_matrix(y_test, y_pred)
print(f"                 Predicted Not Toxic   Predicted Toxic")
print(f"Actual Not Toxic        {cm[0][0]:>4}                {cm[0][1]:>4}")
print(f"Actual Toxic            {cm[1][0]:>4}                {cm[1][1]:>4}")

# Show a few real mistakes -- this is often the most interesting part
# for a writeup: WHERE does the model get confused, and why?
print("\n=== Sample Misclassifications ===")
misclassified = X_test[y_test != y_pred]
mis_labels = y_test[y_test != y_pred]
mis_preds = pd.Series(y_pred, index=X_test.index)[y_test != y_pred]

for idx in list(misclassified.index)[:3]:
    actual = "Toxic" if mis_labels[idx] == 1 else "Not Toxic"
    predicted = "Toxic" if mis_preds[idx] == 1 else "Not Toxic"
    print(f"\nActual: {actual} | Predicted: {predicted}")
    print(f"Text: {misclassified[idx][:150]}")

# One 80/20 split can be lucky. Repeat it 25 times with different splits
# (retraining each time) to see how far the accuracy moves.
print("\n=== Accuracy across 25 different splits ===")
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.base import clone

everything = pd.read_csv("data/toxicity_en.csv").drop_duplicates()
scores = cross_val_score(
    make_pipeline(clone(vectorizer), clone(model)),
    everything["text"], (everything["is_toxic"] == "Toxic").astype(int),
    cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0),
)
print(f"Average {scores.mean():.1%}, lowest {scores.min():.1%}, highest {scores.max():.1%}")
