"""
The published classifier, read straight from docs/model.js.

Why not retrain it? Stage 3 keeps 3,000 terms, but only 1,658 terms appear more
than once in the training comments. The other 1,342 places go to terms seen
once, chosen by a tie-break that differs between computers. So retraining gives
a slightly different model on another machine. Reading the published one gives
the same scores everywhere, with no packages to install.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

TEXT = (Path(__file__).parent / "docs/model.js").read_text(encoding="utf-8")
MODEL = json.loads(TEXT[len("var MODEL="):TEXT.index(";\nif(typeof module")])
STOP = set(MODEL["stop"])


def score(text):
    """Chance of toxic, from 0 to 1: TF-IDF, then logistic regression."""
    words = [w for w in re.findall(r"\b\w\w+\b", text.lower()) if w not in STOP]
    counts = Counter(words + [f"{a} {b}" for a, b in zip(words, words[1:])])
    found = [(n * MODEL["terms"][t][0], MODEL["terms"][t][1]) for t, n in counts.items() if t in MODEL["terms"]]
    length = math.sqrt(sum(v * v for v, _ in found)) or 1
    total = MODEL["intercept"] + sum(v / length * w for v, w in found)
    return 1 / (1 + math.exp(-total))
