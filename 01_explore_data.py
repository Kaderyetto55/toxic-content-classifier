"""
Stage 1: Load and explore the dataset.

Before building any model, we need to understand what we're working with:
- How many examples do we have?
- Is it balanced (roughly equal toxic vs. non-toxic)?
- What does the text actually look like?

This step matters in real T&S work too: you never train or trust a
detection model without first understanding the data it was built on.
"""
import pandas as pd

df = pd.read_csv("data/toxicity_en.csv")

print("Shape (rows, columns):", df.shape)
print("\nColumn names:", list(df.columns))
print("\nClass balance:")
print(df["is_toxic"].value_counts())

print("\n--- Example TOXIC comment ---")
print(df[df["is_toxic"] == "Toxic"]["text"].iloc[0][:200])

print("\n--- Example NOT TOXIC comment ---")
print(df[df["is_toxic"] == "Not Toxic"]["text"].iloc[0][:200])

# Check for missing values / duplicates -- basic data hygiene
print("\nMissing text values:", df["text"].isna().sum())
print("Duplicate rows:", df.duplicated().sum())
