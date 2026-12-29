"""
Stage 11: Classifier against LLM on the golden set, with honest error bars.

Small groups give shaky numbers. "0 wrong out of 6" sounds perfect, but the
true rate could still be far from zero. So every rate comes with a 95% Wilson
interval: the range the real rate plausibly sits in.

Real-life analogy: one quiet week at a new site does not prove it is safe.

Needs no packages and no key.
"""
import csv
import json
import math
from pathlib import Path

from published_model import score

HERE = Path(__file__).parent
GOLD = HERE / "golden"


def wilson(hits, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p, d = hits / n, 1 + z * z / n
    middle, spread = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (middle - spread) / d), min(1.0, (middle + spread) / d)


def rate(hits, n):
    low, high = wilson(hits, n)
    return f"{hits} of {n} ({hits / n:.0%}, range {low:.0%}-{high:.0%})" if n else "none"


def kappa(a, b):
    """Agreement beyond luck: 0 is what guessing gives, 1 is perfect."""
    n, same = len(a), sum(x == y for x, y in zip(a, b)) / len(a)
    luck = sum((a.count(v) / n) * (b.count(v) / n) for v in (True, False))
    return 1.0 if luck == 1 else (same - luck) / (1 - luck)


def load():
    with open(GOLD / "golden_set.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    llm = {d["id"]: d for d in json.loads((GOLD / "llm_session.json").read_text())["decisions"]}
    for r in rows:
        r["id"], r["truth"] = int(r["id"]), r["human"] == "1"
        r["score"] = score(r["text"])
        r["classifier"] = r["score"] >= 0.5
        r["llm"], r["unsure"] = llm[r["id"]]["toxic"], llm[r["id"]]["unsure"]
    return rows


def measure(rows, who):
    tp = sum(r[who] and r["truth"] for r in rows)
    fp = sum(r[who] and not r["truth"] for r in rows)
    fn = sum(not r[who] and r["truth"] for r in rows)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": len(rows) - tp - fp - fn}


def table(head, body):
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in [head, ["---"] * len(head)] + body)


def my_labels():
    """Agreement with a person's own labels, once golden/my_labels.csv is filled in."""
    def read(name):
        with open(GOLD / name, newline="", encoding="utf-8") as f:
            return {int(r["id"]): r["toxic"].strip().lower() == "yes" for r in csv.DictReader(f)
                    if r["toxic"].strip().lower() in ("yes", "no")}
    return read("my_labels.csv"), read("my_relabels.csv")


def report(rows):
    real = [r for r in rows if r["source"] == "real"]
    written = [r for r in rows if r["source"] == "written"]
    out = ["# Classifier against LLM: results", "Written by `11_compare_reviewers.py`.",
           "## Real comments", f"{len(real)} comments, half labeled toxic by Surge AI's annotators."]
    m = {w: measure(real, w) for w in ("classifier", "llm")}
    out.append(table(["", "Classifier", "LLM"], [
        ["Right overall", *(rate(x["tp"] + x["tn"], len(real)) for x in m.values())],
        ["Precision: flags that were right", *(rate(x["tp"], x["tp"] + x["fp"]) for x in m.values())],
        ["Recall: toxic comments caught", *(rate(x["tp"], x["tp"] + x["fn"]) for x in m.values())],
        ["Harmless comments flagged", *(rate(x["fp"], x["fp"] + x["tn"]) for x in m.values())]]))

    out += ["## False alarms on neutral sentences, by topic",
            f"{len(written)} harmless sentences written for this test. Every flag is a mistake."]
    groups = sorted({r["topic"] for r in written})
    out.append(table(["Topic", "Classifier flagged", "LLM flagged"],
                     [[g, *(rate(sum(r[w] for r in written if r["topic"] == g),
                                 sum(r["topic"] == g for r in written)) for w in ("classifier", "llm"))]
                      for g in groups] +
                     [["**All**", *(rate(sum(r[w] for r in written), len(written)) for w in ("classifier", "llm"))]]))

    harmless = [r for r in real if not r["truth"] and r["topic"] != "none"]
    out.append(f"Real harmless comments that mention one of these topics: only {len(harmless)}. The classifier "
               f"flagged {sum(r['classifier'] for r in harmless)} and the LLM {sum(r['llm'] for r in harmless)}. "
               "That is too few to say anything, which is why the written sentences exist.")

    split = [r for r in real if r["classifier"] != r["llm"]]
    llm_right = sum(r["llm"] == r["truth"] for r in split)
    out += ["## Where they disagree",
            f"They disagree on {len(split)} of {len(real)} real comments. The LLM matches the human label on "
            f"{llm_right} of those, the classifier on {len(split) - llm_right}."]

    def route(name, person, decide):
        machine = [r for r in real if not person(r)]
        wrong = sum(decide(r) != r["truth"] for r in machine)
        return [name, len(real) - len(machine), rate(wrong, len(machine))]
    nobody = lambda r: False
    out += ["## Who should decide?", "Mistakes left among the comments a machine decides alone.",
            table(["Set-up", "Comments a person reads", "Machine mistakes"], [
                route("Classifier alone", nobody, lambda r: r["classifier"]),
                route("Classifier, person takes 40-60%", lambda r: .4 <= r["score"] <= .6, lambda r: r["classifier"]),
                route("LLM alone", nobody, lambda r: r["llm"]),
                route("LLM, person takes the unsure ones", lambda r: r["unsure"], lambda r: r["llm"]),
                route("Both must agree, person takes the rest", lambda r: r["unsure"] or r["classifier"] != r["llm"],
                      lambda r: r["llm"])])]

    first, second = my_labels()
    out.append("## A person's own labels")
    if first:
        both = [r for r in rows if r["id"] in first]
        mine = [first[r["id"]] for r in both]
        out.append(table(["Agreement with the author's labels", "Same answer", "Kappa"], [
            [name, rate(sum(x == y for x, y in zip(mine, theirs)), len(both)), f"{kappa(mine, theirs):.2f}"]
            for name, theirs in (("Surge AI", [r["truth"] for r in both]),
                                 ("LLM", [r["llm"] for r in both]),
                                 ("Classifier", [r["classifier"] for r in both]))]))
        again = sorted(set(first) & set(second))
        if again:
            a, b = [first[i] for i in again], [second[i] for i in again]
            out.append(f"Labeled twice: same answer on {rate(sum(x == y for x, y in zip(a, b)), len(a))}, kappa {kappa(a, b):.2f}.")
    else:
        out.append("Not done yet. `golden/my_labels.csv` and `golden/my_relabels.csv` are waiting to be filled in.")

    api = GOLD / "llm_api.json"
    if api.exists():
        saved = json.loads(api.read_text())
        by_id = {d["id"]: d["toxic"] for d in saved["decisions"]}
        usable = [r for r in real if by_id.get(r["id"]) is not None]
        out += ["## The clean API run", f"Right on {rate(sum(by_id[r['id']] == r['truth'] for r in usable), len(usable))} "
                f"real comments. Cost: ${saved['cost_usd']:.2f}."]
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    text = report(load())
    (GOLD / "results.md").write_text(text, encoding="utf-8")
    print(text)
