import os
import re
import sys
import nltk
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer

from lexicons import AGENTIVE, PASSIVE, DISCIPLINE, FRAGILITY, BODY

LEXICONS = {
    "agentive":   AGENTIVE,
    "passive":    PASSIVE,
    "discipline": DISCIPLINE,
    "fragility":  FRAGILITY,
    "body":       BODY,
}

TRANSCRIPTS_DIR = "transcripts"
CATEGORIES = ["female_focused", "male_focused", "mixed"]


def clean_text(text):
    text = text.lower()
    text = re.sub(r"\[.*?\]", " ", text)
    text = re.sub(r"\d{1,2}:\d{2}(:\d{2})?", " ", text)
    text = re.sub(r"\d+\s*,?\s*(hours?|minutes?|seconds?)", " ", text)
    text = re.sub(r"\b(hours?|minutes?|seconds?)\b", " ", text)
    text = re.sub(r"\bchapter\s+\d+\b.*", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_hits(tokens, text, terms):
    hits = 0
    for term in terms:
        if " " in term:
            hits += text.count(term)
        else:
            hits += tokens.count(term)
    return hits


def analyze_file(filepath, sia):
    with open(filepath, encoding="utf-8", errors="ignore") as f:
        raw = f.read()

    text = clean_text(raw)
    tokens = nltk.word_tokenize(text)
    total = len(tokens)

    if total == 0:
        print(f"  WARNING: {filepath} is empty after cleaning, skipping.")
        return None

    row = {
        "file":      os.path.basename(filepath),
        "tokens":    total,
        "sentiment": round(sia.polarity_scores(text)["compound"], 4),
    }
    for name, terms in LEXICONS.items():
        hits = count_hits(tokens, text, terms)
        row[name] = round(hits / total * 1000, 2)

    return row


def main():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("sentiment/vader_lexicon")
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)

    sia = SentimentIntensityAnalyzer()
    results = []

    for category in CATEGORIES:
        cat_dir = os.path.join(TRANSCRIPTS_DIR, category)
        if not os.path.isdir(cat_dir):
            continue
        files = [f for f in os.listdir(cat_dir) if f.endswith(".txt")]
        if not files:
            continue
        print(f"Processing {category}/  ({len(files)} file(s))")
        for fname in sorted(files):
            row = analyze_file(os.path.join(cat_dir, fname), sia)
            if row:
                row["category"] = category
                results.append(row)

    if not results:
        print("\nNo .txt files found. Drop transcripts into "
              "transcripts/female_focused/, transcripts/male_focused/, "
              "or transcripts/mixed/ and re-run.")
        sys.exit(1)

    df = pd.DataFrame(results)

    col_order = ["category", "file", "tokens", "agentive", "passive",
                 "discipline", "fragility", "body", "sentiment"]
    df = df[col_order]
    df.to_csv("results.csv", index=False)

    metric_cols = ["agentive", "passive", "discipline",
                   "fragility", "body", "sentiment"]
    summary = df.groupby("category")[metric_cols].mean().round(3)

    width = 80
    print("\n" + "=" * width)
    print(" GENDERED FRAMING ANALYSIS — average per category")
    print(" (scores per 1 000 tokens except sentiment −1..+1)")
    print("=" * width)
    print(summary.to_string())
    print("=" * width)
    print(f"\nFull per-file results saved to results.csv"
          f"  ({len(df)} transcript(s))\n")


if __name__ == "__main__":
    main()
