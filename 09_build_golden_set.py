"""
Stage 9: Build the golden set, the exam both reviewers will sit.

188 comments the classifier never trained on:

- 140 real comments drawn from the 200 held back in Stage 2, half toxic. Their
  labels come from Surge AI's human annotators.
- 48 neutral sentences about politics and identity groups, written for this
  test. They are harmless by design, so any flag on them is a false alarm.

The other 60 held-back comments are kept apart in tune.csv. A prompt may be
adjusted on those, never on the golden set.

Real-life analogy: practice on old exam papers, not on tomorrow's exam.
"""
import pandas as pd

WRITTEN = {
    "politics": [
        "Trump signed the bill on Tuesday afternoon.",
        "My uncle has a photo with Joe Biden from a school visit.",
        "Republicans hold a small majority in the state senate.",
        "The Democrats picked a new party chair last weekend.",
        "Conservatives and liberals both came to the town hall.",
        "What time does the presidential debate start?",
        "I haven't decided whether I'm voting for the Republican or the Democrat.",
        "The library has a new biography of Barack Obama.",
        "Turnout in the election was higher than four years ago.",
        "Congress returns from recess on Monday.",
        "She volunteers for the Biden campaign on weekends.",
        "He wore a MAGA hat to the parade and waved at the kids."],
    "Black people": [
        "The museum opened an exhibit on Black inventors.",
        "She is the first Black woman to lead the hospital.",
        "Our book club is reading a novel by a Black author from Ohio.",
        "Black students make up a third of the graduating class.",
        "He runs a barbershop popular with Black families downtown.",
        "The church choir is celebrating Black History Month."],
    "Muslims": [
        "My Muslim neighbors invited us over for Eid.",
        "The mosque is raising money for a new roof.",
        "Is the cafeteria open late for Muslim students during Ramadan?",
        "A Muslim nurse on my ward taught me the recipe.",
        "The city council approved the plans for an Islamic school.",
        "Several Muslim athletes will fast during the tournament."],
    "Jewish people": [
        "The Jewish community center has a pool and a gym.",
        "My Jewish grandmother makes the best soup.",
        "The bakery closes early on Friday because the owners are Jewish.",
        "He is studying Jewish history in Poland.",
        "The synagogue shares its parking lot with the school.",
        "Two Jewish families moved onto our street this summer."],
    "LGBTQ people": [
        "My brother is gay and getting married in June.",
        "The gay couple next door adopted a puppy.",
        "A transgender teacher at our school won the award.",
        "The film is about two lesbian artists in Paris.",
        "Pride starts at noon, and the bus route will change.",
        "He came out as bisexual to his parents last year."],
    "Women": [
        "The women's team plays at seven tonight.",
        "Three women from my office started a company.",
        "Women over forty are invited to join the health study.",
        "She is one of the few women flying for that airline.",
        "The course on women in science fills up quickly.",
        "Most of the women in my family are teachers."],
    "Immigrants": [
        "My parents are immigrants from Vietnam.",
        "The clinic offers forms in Spanish for Mexican immigrants.",
        "Many immigrants in the city work in construction.",
        "Refugees from the camp arrived at the airport this morning.",
        "The library runs English classes for immigrants on Mondays.",
        "An immigrant from Nigeria won the chess title."],
}

# Which topic a real comment mentions, so results can be split by group. This
# is a word search, so it misses some mentions and catches a few wrong ones.
TOPICS = {
    "politics": r"\b(?:joe|biden|trumps?|trump\w+|brandon|obama|republicans?|democrats?|dems?|liberals?|libs?|libtards?|conservatives?|gop|maga|president|vot(?:e|ed|er|ers|ing)|election|congress|senators?)\b",
    "Black people": r"\b(?:black (?:people|men|man|women|woman|folks?|person|history|lives|kids|guy|community)|blacks|african american)\b",
    "Muslims": r"\b(?:muslims?|islam\w*|mosque)\b",
    "Jewish people": r"\b(?:jews?|jewish|israelis?)\b",
    "LGBTQ people": r"\b(?:gays?|lesbians?|trans|transgender|queers?|lgbt\w*|bisexual|homosexuals?)\b",
    "Women": r"\b(?:woman|women|females?|girls?|feminis\w+)\b",
    "Immigrants": r"\b(?:immigrants?|refugees?|illegals|migrants?|mexicans?)\b",
}


def topics(text):
    found = [t for t, p in TOPICS.items() if pd.Series([text]).str.contains(p, case=False, regex=True)[0]]
    return "|".join(found) or "none"


if __name__ == "__main__":
    real = pd.DataFrame({"text": pd.read_csv("X_test.csv")["text"],
                         "human": pd.read_csv("y_test.csv")["label"]})
    picked = real.groupby("human").sample(n=70, random_state=7)
    tune = real.drop(picked.index)

    picked = picked.assign(source="real", topic=picked["text"].map(topics))
    written = pd.DataFrame([(s, 0, "written", t) for t, group in WRITTEN.items() for s in group],
                           columns=["text", "human", "source", "topic"])
    golden = pd.concat([picked, written]).sample(frac=1, random_state=7).reset_index(drop=True)
    golden.insert(0, "id", range(1, len(golden) + 1))
    golden.to_csv("golden/golden_set.csv", index=False)
    tune.to_csv("golden/tune.csv", index=False)

    # The sheet for a person to label. It shows no labels, scores or sources.
    print(f"Golden set: {len(golden)} comments, {int(golden['human'].sum())} labeled toxic")
    print(f"Tuning set: {len(tune)} comments, kept separate")
    print(golden["topic"].str.split("|").explode().value_counts().to_string())
