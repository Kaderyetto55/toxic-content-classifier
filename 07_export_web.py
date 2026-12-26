"""
Stage 7: Export the trained model for the web page in docs/.

Logistic regression is only a list of weights, so the browser can run the
real model with no server. We export the vocabulary (IDF and weight per
term), the stop words, and the test-set scores for the threshold slider.
No comment text from the dataset is exported.
"""
import json
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

vectorizer = joblib.load("vectorizer.joblib")
model = joblib.load("model.joblib")
weights = model.coef_[0]
names = vectorizer.get_feature_names_out()

# Softened on the page's word list only. The model itself uses the real words.
ROUGH = re.compile(r"(fuck|shit|bitch|libtard|trumptard|retard|cunt|asshole)")


def mask(term):
    return ROUGH.sub(lambda m: m[0][0] + "*" * (len(m[0]) - 2) + m[0][-1], term)


order = weights.argsort()
X_test = pd.read_csv("X_test.csv")["text"]
y_test = pd.read_csv("y_test.csv")["label"]
probs = model.predict_proba(vectorizer.transform(X_test))[:, 1]

data = {
    "intercept": round(float(model.intercept_[0]), 6),
    "stop": sorted(ENGLISH_STOP_WORDS),
    "terms": {n: [round(float(i), 5), round(float(w), 5)]
              for n, i, w in zip(names, vectorizer.idf_, weights)},
    "toxicWords": [[mask(names[i]), round(float(weights[i]), 2)] for i in order[::-1][:10]],
    "calmWords": [[mask(names[i]), round(float(weights[i]), 2)] for i in order[:10]],
    "test": [[round(float(p), 4), int(y)] for p, y in zip(probs, y_test)],
}
with open("docs/model.js", "w") as f:
    f.write("var MODEL=" + json.dumps(data, separators=(",", ":")) + ";\n"
            "if(typeof module!=='undefined')module.exports=MODEL;\n")

# Python's own scores for every comment, so test/ can prove the browser agrees.
df = pd.read_csv("data/toxicity_en.csv")
with open("test/expected.json", "w") as f:
    json.dump([round(float(p), 5) for p in
               model.predict_proba(vectorizer.transform(df["text"]))[:, 1]], f)
print("Wrote docs/model.js and test/expected.json")
