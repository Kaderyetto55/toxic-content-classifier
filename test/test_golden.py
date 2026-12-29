"""Checks behind the classifier and LLM comparison. Needs no packages and no key."""
import csv
import importlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from published_model import MODEL, score                                # noqa: E402

compare, llm = (importlib.import_module(m) for m in ("11_compare_reviewers", "10_llm_review"))


def read(path):
    with open(ROOT / path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class GoldenSet(unittest.TestCase):
    def setUp(self):
        self.golden, self.tune = read("golden/golden_set.csv"), read("golden/tune.csv")
        self.real = [r for r in self.golden if r["source"] == "real"]

    def test_the_python_reader_matches_the_published_scores(self):
        expected = json.loads((ROOT / "test/expected.json").read_text())["original"]
        for row, want in zip(read("data/toxicity_en.csv"), expected):
            self.assertAlmostEqual(score(row["text"]), want, delta=0.001)

    def test_no_golden_comment_was_used_in_training(self):
        """The published model carries its held-back scores and labels. Golden plus tuning must be exactly those 200."""
        held_back = sorted((round(p, 3), y) for p, y in MODEL["test"])
        ours = sorted((round(score(r["text"]), 3), int(r["human"])) for r in self.real + self.tune)
        self.assertEqual(len(ours), 200)
        for (p, y), (q, z) in zip(held_back, ours):
            self.assertAlmostEqual(p, q, delta=0.002)
        self.assertEqual(sum(y for _, y in held_back), sum(y for _, y in ours))

    def test_golden_and_tuning_sets_do_not_overlap(self):
        self.assertFalse({r["text"] for r in self.golden} & {r["text"] for r in self.tune})

    def test_the_llm_answered_every_comment_once(self):
        ids = [d["id"] for d in json.loads((ROOT / "golden/llm_session.json").read_text())["decisions"]]
        self.assertEqual(sorted(ids), [int(r["id"]) for r in self.golden])

    def test_saved_results_are_up_to_date(self):
        self.assertEqual((ROOT / "golden/results.md").read_text(encoding="utf-8"), compare.report(compare.load()))


class Maths(unittest.TestCase):
    def test_wilson_interval(self):
        low, high = compare.wilson(0, 6)
        self.assertEqual((round(low, 2), round(high, 2)), (0.0, 0.39))
        low, high = compare.wilson(50, 100)
        self.assertEqual((round(low, 3), round(high, 3)), (0.404, 0.596))

    def test_kappa(self):
        self.assertEqual(compare.kappa([True, False], [True, False]), 1)
        self.assertAlmostEqual(compare.kappa([True, True, False, False], [True, False, True, False]), 0)


class ApiScript(unittest.TestCase):
    """Uses a stand-in for the API, so these tests are free and send nothing."""
    def ask(self, stop, text=""):
        reply = SimpleNamespace(stop_reason=stop, usage=SimpleNamespace(input_tokens=10, output_tokens=5),
                                content=[SimpleNamespace(type="text", text=text)])
        return llm.review(SimpleNamespace(messages=SimpleNamespace(create=lambda **_: reply)), "hello")

    def test_a_normal_answer(self):
        self.assertTrue(self.ask("end_turn", '{"rule": "T3", "unsure": false}')["toxic"])
        self.assertFalse(self.ask("end_turn", '{"rule": "N3", "unsure": false}')["toxic"])

    def test_a_refusal_goes_to_a_person(self):
        answer = self.ask("refusal")
        self.assertIsNone(answer["toxic"])
        self.assertTrue(answer["unsure"])


if __name__ == "__main__":
    unittest.main()
