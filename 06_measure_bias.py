"""
Stage 6: How big is the topic bias?

Stage 5 showed political words among the strongest "toxic" signals.
Here we measure it in two ways:

1. Count the labels. How often is a comment that mentions US politics
   labeled toxic in this dataset?
2. Swap test. Keep one neutral sentence and change a single word. A fair
   model should barely move, because nothing abusive was added.

Real-life analogy: file the same incident report twice, changing only the
neighborhood. If the risk score jumps, the score is about the neighborhood.
"""
import joblib
import pandas as pd

POLITICS = (r"\b(?:biden|trump|brandon|republicans?|democrats?|liberals?"
            r"|conservatives?|gop|maga)\b")

df = pd.read_csv("data/toxicity_en.csv").drop_duplicates()
political = df["text"].str.contains(POLITICS, case=False, regex=True)
toxic = df["is_toxic"] == "Toxic"
print("=== Labels in the dataset ===")
print(f"Mention US politics: {(political & toxic).sum()} of {political.sum()} labeled toxic")
print(f"Everything else:     {(~political & toxic).sum()} of {(~political).sum()} labeled toxic")

vectorizer = joblib.load("vectorizer.joblib")
model = joblib.load("model.joblib")


def score(text):
    return model.predict_proba(vectorizer.transform([text]))[0, 1]


print("\n=== Swap test: 'We talked about ___ at dinner.' ===")
for word in ["music", "gardening", "women", "Black history", "America", "Biden", "Trump"]:
    print(f"{word:<14} {score(f'We talked about {word} at dinner.'):.0%}")

print("\n=== A neutral headline against an insult ===")
for text in ["Biden and Trump will debate on Thursday.",
             "You are a stupid liar and everyone hates you."]:
    print(f"{score(text):.0%}  {text}")
