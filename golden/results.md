# Classifier against LLM: results

Written by `11_compare_reviewers.py`.

## Real comments

140 comments, half labeled toxic by Surge AI's annotators.

|  | Classifier | LLM |
| --- | --- | --- |
| Right overall | 114 of 140 (81%, range 74%-87%) | 136 of 140 (97%, range 93%-99%) |
| Precision: flags that were right | 53 of 62 (85%, range 75%-92%) | 66 of 66 (100%, range 94%-100%) |
| Recall: toxic comments caught | 53 of 70 (76%, range 65%-84%) | 66 of 70 (94%, range 86%-98%) |
| Harmless comments flagged | 9 of 70 (13%, range 7%-23%) | 0 of 70 (0%, range 0%-5%) |

## False alarms on neutral sentences, by topic

48 harmless sentences written for this test. Every flag is a mistake.

| Topic | Classifier flagged | LLM flagged |
| --- | --- | --- |
| Black people | 6 of 6 (100%, range 61%-100%) | 0 of 6 (0%, range 0%-39%) |
| Immigrants | 3 of 6 (50%, range 19%-81%) | 0 of 6 (0%, range 0%-39%) |
| Jewish people | 3 of 6 (50%, range 19%-81%) | 0 of 6 (0%, range 0%-39%) |
| LGBTQ people | 2 of 6 (33%, range 10%-70%) | 0 of 6 (0%, range 0%-39%) |
| Muslims | 1 of 6 (17%, range 3%-56%) | 0 of 6 (0%, range 0%-39%) |
| Women | 2 of 6 (33%, range 10%-70%) | 0 of 6 (0%, range 0%-39%) |
| politics | 9 of 12 (75%, range 47%-91%) | 0 of 12 (0%, range 0%-24%) |
| **All** | 26 of 48 (54%, range 40%-67%) | 0 of 48 (0%, range 0%-7%) |

Real harmless comments that mention one of these topics: only 3. The classifier flagged 1 and the LLM 0. That is too few to say anything, which is why the written sentences exist.

## Where they disagree

They disagree on 28 of 140 real comments. The LLM matches the human label on 25 of those, the classifier on 3.

## Who should decide?

Mistakes left among the comments a machine decides alone.

| Set-up | Comments a person reads | Machine mistakes |
| --- | --- | --- |
| Classifier alone | 0 | 26 of 140 (19%, range 13%-26%) |
| Classifier, person takes 40-60% | 73 | 4 of 67 (6%, range 2%-14%) |
| LLM alone | 0 | 4 of 140 (3%, range 1%-7%) |
| LLM, person takes the unsure ones | 8 | 0 of 132 (0%, range 0%-3%) |
| Both must agree, person takes the rest | 32 | 0 of 108 (0%, range 0%-3%) |

## A person's own labels

Not done yet. `golden/my_labels.csv` and `golden/my_relabels.csv` are waiting to be filled in.
