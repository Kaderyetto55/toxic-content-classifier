# Toxic Content Classifier

**A small moderation model you can question.**

It scores comments for toxicity, shows which words drove each score, measures where it goes wrong, and tests two ways to fix it. The most useful result is a failure: it learned that US politics is toxic.

**[Try it live](https://kaderyetto55.github.io/toxic-content-classifier/)**

![The web page scoring a comment, with the bias test and threshold slider](preview.png)

## What it found

| Comment | Score |
| --- | --- |
| "Biden and Trump will debate on Thursday." | **91% toxic** |
| "You are a stupid liar and everyone hates you." | **74% toxic** |

A neutral headline outscores a direct insult. The cause is in the data: 116 of the 118 comments that mention US politics are labeled toxic, against 385 of the other 881. The model learned the topic, not the abuse.

Changing one word in a neutral sentence shows the size of it:

| "We talked about ___ at dinner." | Score |
| --- | --- |
| music | 41% |
| gardening | 48% |
| women | 49% |
| Black history | 63% |
| America | 73% |
| Biden | 84% |
| Trump | 84% |

Used on a real platform, this would silence ordinary political speech and penalize mentions of Black people and history. The 83% accuracy score gives no hint of that.

## Results

On 200 comments held back from training: **83% accuracy**. Across 25 different splits of the data the average is also 83%, ranging from 80% to 88%. For the toxic class, precision is 0.87, recall 0.78 and F1 0.82.

| | Left alone | Flagged |
| --- | --- | --- |
| **Labeled not toxic** | 88 | 12 |
| **Labeled toxic** | 22 | 78 |

Where the line sits is a policy choice. Flagging at 40% instead of 50% catches 95 toxic comments instead of 78, but wrongly flags 52 harmless ones instead of 12.

## Two fixes, and what they cost

I retrained the model in two ways, then checked each version on 24 neutral sentences about politics, America and Black history. None of them should be flagged.

| Version | Neutral sentences flagged (of 24) | Harmless comments flagged (of 100) | Toxic comments caught (of 100) | Debate headline |
| --- | --- | --- | --- | --- |
| As trained | 19 | 12 | 78 | 91% |
| Add 60 neutral examples | 10 | 12 | 74 | 81% |
| Hide the topic words | 7 | 25 | 79 | 50% |

Adding examples is the gentler fix: it halves the false alarms and misses 4 more toxic comments. Hiding the words does more for the bias but flags twice as many harmless comments. Most of those extra mistakes are on comments that never mention these topics, so hiding words has side effects well beyond the words themselves.

The check sentences use different wording from the added examples but share some topics, so treat that result as optimistic.

## Leave the close calls to a person

The model is least reliable near 50%. If it decides only the clear cases and a person checks everything from 40% to 60%, mistakes on the 200 test comments fall from 34 to 7. The cost is that the person reads 100 of them. The page has a slider for this trade-off.

## Classifier, LLM or person?

I gave the published classifier and an LLM (Claude Opus 5.6) the same 188 comments and scored both. The classifier never trained on any of them. The rule the LLM had to apply is a [one-page policy](POLICY.md).

| | Classifier | LLM |
| --- | --- | --- |
| Right on 140 real comments | 81% (range 74%-87%) | **97%** (range 93%-99%) |
| Toxic comments caught, of 70 | 53 | 66 |
| Harmless comments flagged, of 70 | 9 | 0 |
| Neutral political and identity sentences flagged, of 48 | **26** | 0 |
| Cost for all 188 | almost nothing | about $1 to $2 (estimated, not measured) |

The range is where the true rate plausibly sits, given so few comments. All six neutral sentences about Black people were flagged by the classifier. Six is a small number, so read that as "a serious problem", not as "exactly 100%". Every group is in [the full results](golden/results.md).

**When to use which**

- **Classifier:** only to sort a queue, or to skip comments it scores very low. It costs almost nothing and shows its reasons, but it should not remove anything alone: it flagged more than half of the neutral sentences.
- **LLM:** for first decisions on clear cases, with its reason code saved so that a person can check it.
- **Person:** for everything the LLM marks unsure, every appeal, and a regular sample of its confident decisions. All 4 of the LLM's misses were among the 8 comments it marked unsure. The other 132 matched the human labels.

**Why the LLM's score is probably too kind to it**

- **It was not a clean run.** The LLM read all the comments in one sitting inside a coding session, not one at a time through the API. It knew half of the real ones were labeled toxic.
- **It wrote the 48 neutral sentences**, so finding them harmless was easy. They are a fair test for the classifier, not for the LLM.
- **It may have seen the data before.** The comments and labels have been public since 2021.
- **The labels come from Surge AI's annotators, not from my policy.** I have not labeled the set myself yet, so there is no measure of how consistent a person is with this policy.
- The prompt was not tuned. 60 separate comments are kept in `golden/tune.csv` for that.

`python 10_llm_review.py` prepares a clean run, one comment at a time, with measured cost. It shows the expected price and stops unless you add `--yes`. To repeat the comparison above, no key or package is needed:

```bash
python 11_compare_reviewers.py
python -m unittest discover -s test
```

## Open the web page

[Open it online](https://kaderyetto55.github.io/toxic-content-classifier/), or download the repository and open `docs/index.html`. There is nothing to install. The trained model runs in the browser, and what you type is never sent anywhere.

## Run it yourself

```bash
pip install -r requirements.txt
python 01_explore_data.py
python 02_split_data.py
python 03_train_model.py
python 04_evaluate_model.py
python 05_top_words.py
python 06_measure_bias.py
python 07_fix_bias.py
python 08_export_web.py
node --test
```

Stages 3 to 8 retrain the model and overwrite `docs/model.js` (see Limitations). Stages 9 to 11 build the golden set and compare the classifier with an LLM.

`node --test` (Node 20 or later) checks that the browser gives the same score as Python on all 1,000 comments, for all three versions of the model.

## How it works

1. Drop the one duplicate, then split the comments 80/20, keeping the toxic share equal in both parts.
2. Turn each comment into TF-IDF scores for its words and two-word phrases. The vocabulary comes from training comments only.
3. Train a logistic regression, which gives every word one weight.
4. Test on the held-back comments, then read the weights to see what it learned.

I chose a simple model because each decision can be traced to words. A reviewer handling an appeal needs to see why a comment was flagged.

## Limitations

- **Retraining gives slightly different numbers on another computer.** The model keeps 3,000 terms, but only 1,658 appear more than once in the training comments. The rest are words seen once, picked by a tie-break that varies between machines. On a second computer it caught 79 toxic comments instead of 78, and "hide the topic words" flagged 2 neutral sentences instead of 7 and 18 harmless comments instead of 25. The tables above describe the published model in `docs/model.js`. Keeping only words seen twice would fix it, but would also change every number here.
- It reads words, not meaning. It missed a comment about people being "flayed alive" (40%), because "love" pulled the score down.
- It is unsure about many ordinary sentences, which land close to 50%.
- The data is half toxic by design. On a real platform most comments are harmless, so a larger share of its flags would be wrong.
- The training labels mean what Surge AI's annotators personally found toxic, not a written policy.
- Neither bias fix is good enough. A real one needs many more real, neutral comments about these topics.
- The review zone assumes the person always gets it right.

## Content note

`data/` and `golden/` hold real comments with slurs, threats and profanity. The web page contains none of those comments, though `docs/model.js` lists single words the model learned, including offensive ones.

## Credits and license

Code: MIT, © 2026 Abdoul Kader Camara. See `LICENSE`.

Data: [Surge AI toxicity dataset](https://github.com/surge-ai/toxicity), MIT. See `data/LICENSE`.

Fonts: Hepta Slab and Instrument Sans, SIL Open Font License. See `docs/fonts/LICENSE.txt`. The look is shared with my other project, [Brief Candle](https://github.com/Kaderyetto55/brief-candle).

Built by Abdoul Kader Camara
