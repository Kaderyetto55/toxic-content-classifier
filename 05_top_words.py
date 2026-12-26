"""
Stage 5: Which words actually drove the model's decisions?

This is the payoff of choosing an interpretable model. Logistic
Regression assigns one learned "weight" per word/phrase in the
vocabulary:

- A large POSITIVE weight means "seeing this word pushes the
  prediction toward Toxic."
- A large NEGATIVE weight means "seeing this word pushes the
  prediction toward Not Toxic."

Being able to produce this list -- and defend it -- is exactly the
kind of explainability a real enforcement/appeals process depends on.
If a user appeals a decision, "the model said so" is not an answer;
"here are the specific signals that drove this call" is.
"""
import joblib
import pandas as pd

vectorizer = joblib.load("vectorizer.joblib")
model = joblib.load("model.joblib")

feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]  # one weight per word/phrase in the vocabulary

word_weights = pd.DataFrame({
    "term": feature_names,
    "weight": coefficients
}).sort_values("weight", ascending=False)

print("=== Top 15 words/phrases pushing toward TOXIC ===")
print(word_weights.head(15).to_string(index=False))

print("\n=== Top 15 words/phrases pushing toward NOT TOXIC ===")
print(word_weights.tail(15).sort_values("weight").to_string(index=False))

word_weights.to_csv("word_weights.csv", index=False)
print("\nSaved full list to word_weights.csv")
