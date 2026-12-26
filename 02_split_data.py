"""
Stage 2: Clean the data and split into train/test sets.

Why split at all? If we train AND evaluate on the same data, the model
could just "memorize" the answers and look perfect while actually
learning nothing generalizable. We hold back a chunk of data the model
never sees during training, then test on it -- that's the only honest
way to know if it actually learned the pattern vs. just memorized examples.

Real-life analogy: this is like training a new analyst on 800 past
cases, then testing them on 200 *new* cases they've never seen, rather
than quizzing them on the same 800 cases they just studied.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/toxicity_en.csv")

# Drop the one duplicate row we found in Stage 1
df = df.drop_duplicates().reset_index(drop=True)

# Convert the label to a simple 0/1 the model can work with
# 1 = Toxic, 0 = Not Toxic
df["label"] = (df["is_toxic"] == "Toxic").astype(int)

# 80% train / 20% test, stratified so both sets keep the same
# toxic/not-toxic ratio (important since we care about balance)
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"],
    test_size=0.2,
    random_state=42,      # fixed seed = reproducible split every run
    stratify=df["label"]
)

print(f"Training examples: {len(X_train)}")
print(f"Test examples: {len(X_test)}")
print(f"\nTraining set toxic ratio: {y_train.mean():.2%}")
print(f"Test set toxic ratio: {y_test.mean():.2%}")

# Save the splits so Stage 3 can load them without redoing this work
X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)
print("\nSaved train/test splits to disk.")
