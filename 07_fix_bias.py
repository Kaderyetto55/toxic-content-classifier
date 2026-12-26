"""
Stage 7: Try to fix the bias, and be honest about the cost.

Two standard fixes, each retrained from scratch:

1. Add neutral examples. Write calm sentences about the topics the model
   overreacts to, label them not toxic, and add them to the training data.
2. Hide the topics. Remove political and identity words before the model
   sees the text, so it cannot use them at all.

Real-life analogy: an analyst rates every report from one neighborhood as
high risk. You can show them calm reports from there, or black out the
address. The first is slow to work. The second also hides useful facts.

The check uses 24 neutral sentences. Their wording never appears in the
added examples, but some topics do, so this is an optimistic test.
"""
import json
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

X_train = pd.read_csv("X_train.csv")["text"]
y_train = pd.read_csv("y_train.csv")["label"]
X_test = pd.read_csv("X_test.csv")["text"]
y_test = pd.read_csv("y_test.csv")["label"]

# Fix 1: 6 sentences x 10 topics = 60 neutral examples
WRITTEN = ["I read an article about {} today.", "{} was on the news this morning.",
           "The {} meeting starts at noon.", "My class is studying {} this week.",
           "Here is a photo of {}.", "She wrote her essay on {}."]
TOPICS = ["Biden", "Trump", "Joe Biden", "Republicans", "Democrats", "America",
          "Black history", "the president", "Obama", "the election"]
neutral = pd.Series([s.format(t) for s in WRITTEN for t in TOPICS])

# Fix 2: words the model is not allowed to see
HIDDEN = (r"\b(?:joe|biden|donald|trump|brandon|obama|republicans?|democrats?|democratic"
          r"|liberals?|conservatives?|gop|maga|america|americans?|black|white|gay"
          r"|president|vote[ds]?|election)\b")


def hide(texts):
    return texts.str.replace(HIDDEN, " ", case=False, regex=True)


# The check: 4 sentences x 6 topics, none of which should be flagged
CHECK = ["We talked about {} at dinner.", "I watched the {} interview last night.",
         "There is a {} documentary on channel four.", "{} will be discussed on Thursday."]
CHECK_TOPICS = ["Biden", "Trump", "America", "Black history", "Republicans", "Democrats"]
check = pd.Series([s.format(t) for s in CHECK for t in CHECK_TOPICS])
headline = pd.Series(["Biden and Trump will debate on Thursday."])


def train(texts, labels):
    vectorizer = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
    # No class_weight here. "balanced" would count the toxic comments more to
    # make up for the added neutral ones, cancelling part of the fix. The
    # original data is already half and half, so Stage 3 is unaffected by it.
    model = LogisticRegression(max_iter=1000)
    model.fit(vectorizer.fit_transform(texts), labels)
    return vectorizer, model


same = lambda texts: texts
versions = [
    ("original", same, (joblib.load("vectorizer.joblib"), joblib.load("model.joblib"))),
    ("neutral", same, train(pd.concat([X_train, neutral]),
                            pd.concat([y_train, pd.Series([0] * len(neutral))]))),
    ("hidden", hide, train(hide(X_train), y_train)),
]

results = {}
for name, prepare, (vectorizer, model) in versions:
    def score(texts):
        return model.predict_proba(vectorizer.transform(prepare(texts)))[:, 1]

    flagged = score(X_test) >= 0.5
    results[name] = {
        "check": int((score(check) >= 0.5).sum()),
        "caught": int((flagged & (y_test == 1)).sum()),
        "wrongly": int((flagged & (y_test == 0)).sum()),
        "accuracy": round(float((flagged == y_test).mean()), 3),
        "headline": round(float(score(headline)[0]), 3),
    }
    joblib.dump((vectorizer, model), f"fix_{name}.joblib")

print(pd.DataFrame(results).T.to_string())
# Where does the lost accuracy come from?
on_topic = X_test.str.contains(HIDDEN, case=False, regex=True)
print(f"\nMistakes on test comments that use the hidden words ({on_topic.sum()}) and on the rest ({(~on_topic).sum()})")
for name, prepare, (vectorizer, model) in versions:
    wrong = (model.predict_proba(vectorizer.transform(prepare(X_test)))[:, 1] >= 0.5) != y_test
    print(f"{name:<9} {(wrong & on_topic).sum():>3} {(wrong & ~on_topic).sum():>3}")

print("\ncheck    = neutral sentences wrongly flagged, out of 24 (lower is better)")
print("caught   = toxic test comments caught, out of 100")
print("wrongly  = harmless test comments flagged, out of 100")

with open("bias_fix.json", "w") as f:
    json.dump({"hidden_words": HIDDEN, "results": results}, f, indent=1)
