import os
import re
import nltk
import pandas as pd
from collections import defaultdict, Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nrclex import NRCLex

from lexicons import AGENTIVE, PASSIVE, DISCIPLINE, FRAGILITY, BODY

LEXICONS = {
    "agentive": AGENTIVE,
    "passive": PASSIVE,
    "discipline": DISCIPLINE,
    "fragility": FRAGILITY,
    "body": BODY,
}

TRANSCRIPTS_DIR = "transcripts"
CATEGORIES = ["female_focused", "male_focused", "mixed"]

NRC_EMOTIONS = ["fear", "anger", "anticipation", "trust", "surprise",
                "positive", "negative", "sadness", "disgust", "joy"]


# ── helpers ───────────────────────────────────────────────────────────────────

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


def display_clean(text):
    """Remove noise but keep capitalization and punctuation for readable quotes."""
    text = re.sub(r"\[.*?\]", " ", text)                        # [Music]
    text = re.sub(r"\([A-Z][A-Z\s]+\)", " ", text)              # (TYPEWRITER CLACKS)
    text = re.sub(r"\d{1,2}:\d{2}(:\d{2})?", " ", text)
    text = re.sub(r"\d+\s*,?\s*(hours?|minutes?|seconds?)", " ", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"\b(hours?|minutes?|seconds?)\b", " ", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"(?i)\bchapter\s+\d+\b[^\n]*", " ", text)
    text = re.sub(r"[^\x20-\x7E\n]", "", text)                  # BOM / non-ASCII
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_sentences(raw):
    text = display_clean(raw)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    cleaned = []
    for s in sentences:
        s = re.sub(r"^[\s,\-–—]+", "", s).strip()   # strip leading punctuation
        if len(s) > 30:
            cleaned.append(s)
    return cleaned


def sentence_lexicon_score(sentence, terms):
    text = clean_text(sentence)
    tokens = nltk.word_tokenize(text)
    hits = 0
    for term in terms:
        if " " in term:
            hits += text.count(term)
        else:
            hits += tokens.count(term)
    return hits / max(len(tokens), 1) * 1000


def load_corpus():
    corpus = []
    for cat in CATEGORIES:
        cat_dir = os.path.join(TRANSCRIPTS_DIR, cat)
        if not os.path.isdir(cat_dir):
            continue
        for fname in sorted(os.listdir(cat_dir)):
            if not fname.endswith(".txt"):
                continue
            path = os.path.join(cat_dir, fname)
            with open(path, encoding="utf-8", errors="ignore") as f:
                raw = f.read()
            title = re.sub(r"\s*\(.*?\)\s*\.txt$", "", fname).strip()
            corpus.append({
                "category": cat,
                "file": fname,
                "title": title,
                "raw": raw,
                "clean": clean_text(raw),
            })
    return corpus


# ── Analysis 2: TF-IDF distinctive vocabulary ────────────────────────────────

def analysis_tfidf(corpus):
    print("\n" + "=" * 80)
    print(" ANALYSIS 2 — Distinctive vocabulary per category (TF-IDF)")
    print("=" * 80)

    cat_texts = defaultdict(list)
    for doc in corpus:
        cat_texts[doc["category"]].append(doc["clean"])
    cat_names = list(cat_texts.keys())
    combined = [" ".join(cat_texts[c]) for c in cat_names]

    vec = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
    )
    tfidf_matrix = vec.fit_transform(combined)
    feature_names = vec.get_feature_names_out()

    for i, cat in enumerate(cat_names):
        scores = tfidf_matrix[i].toarray().flatten()
        top_idx = scores.argsort()[::-1][:20]
        top_terms = [
            (feature_names[j], round(float(scores[j]), 4)) for j in top_idx
        ]
        label = cat.replace("_", " ").title()
        print(f"\n  {label}:")
        for term, score in top_terms:
            print(f"    {term:<30} {score:.4f}")


# ── Analysis 3: NRC emotion profile ──────────────────────────────────────────

def analysis_emotions(corpus):
    print("\n" + "=" * 80)
    print(" ANALYSIS 3 — Emotion profile per category (NRC lexicon)")
    print("=" * 80)

    cat_emotion_totals = defaultdict(lambda: defaultdict(float))
    cat_token_totals = defaultdict(int)
    film_emotions = []

    nrc = NRCLex()
    for doc in corpus:
        word_tokens = nltk.word_tokenize(doc["clean"])
        nrc.load_token_list(word_tokens)
        raw_counts = nrc.raw_emotion_scores
        n_tokens = len(word_tokens)
        row = {"category": doc["category"], "title": doc["title"]}
        for emo in NRC_EMOTIONS:
            count = raw_counts.get(emo, 0)
            row[emo] = round(count / max(n_tokens, 1) * 1000, 3)
            cat_emotion_totals[doc["category"]][emo] += count
            cat_token_totals[doc["category"]] += n_tokens
        film_emotions.append(row)

    cat_avg = {}
    for cat in CATEGORIES:
        if cat not in cat_token_totals:
            continue
        total_tok = cat_token_totals[cat]
        cat_avg[cat] = {
            emo: round(
                cat_emotion_totals[cat][emo] / max(total_tok, 1) * 1000, 3
            )
            for emo in NRC_EMOTIONS
        }

    df_cat = pd.DataFrame(cat_avg).T
    print("\n  Average emotion rates per 1 000 tokens by category:\n")
    print(df_cat.to_string())

    df_film = pd.DataFrame(film_emotions).set_index(["category", "title"])
    print("\n  Per-film emotion rates:\n")
    print(df_film[NRC_EMOTIONS].to_string())


# ── Analysis 4: Top lexicon hit words per category ───────────────────────────

def analysis_lexicon_words(corpus):
    print("\n" + "=" * 80)
    print(" ANALYSIS 4 — Top lexicon hit words per category")
    print("=" * 80)

    cat_counters = {
        cat: {lex_name: Counter() for lex_name in LEXICONS}
        for cat in CATEGORIES
    }

    for doc in corpus:
        tokens = nltk.word_tokenize(doc["clean"])
        cat = doc["category"]
        for lex_name, terms in LEXICONS.items():
            for term in terms:
                if " " in term:
                    count = doc["clean"].count(term)
                else:
                    count = tokens.count(term)
                if count:
                    cat_counters[cat][lex_name][term] += count

    for cat in CATEGORIES:
        if not any(cat_counters[cat][ln] for ln in LEXICONS):
            continue
        label = cat.replace("_", " ").title()
        print(f"\n  {label}:")
        for lex_name, counter in cat_counters[cat].items():
            top = counter.most_common(10)
            hits_str = "  ".join(f"{w}({n})" for w, n in top) if top else "(none)"
            print(f"    {lex_name:<12}: {hits_str}")


# ── Analysis 5: Most extreme sentences ───────────────────────────────────────

def analysis_extreme_sentences(corpus):
    print("\n" + "=" * 80)
    print(" ANALYSIS 5 — Most extreme sentences per metric & category")
    print("=" * 80)

    results = defaultdict(lambda: defaultdict(list))

    for doc in corpus:
        sentences = split_into_sentences(doc["raw"])
        cat = doc["category"]
        for sent in sentences:
            for lex_name, terms in LEXICONS.items():
                score = sentence_lexicon_score(sent, terms)
                if score > 0:
                    results[cat][lex_name].append((score, sent, doc["title"]))

    for cat in CATEGORIES:
        if cat not in results:
            continue
        label = cat.replace("_", " ").title()
        print(f"\n  ── {label} ──")
        for lex_name in LEXICONS:
            hits = results[cat][lex_name]
            if not hits:
                continue
            hits.sort(reverse=True)
            top3 = hits[:3]
            print(f"\n    [{lex_name.upper()}]")
            for score, sent, title in top3:
                display = sent if len(sent) <= 160 else sent[:157] + "..."
                print(f"      ({score:.1f}) [{title}] {display}")


# ── Analysis 6: Cross-film similarity map ────────────────────────────────────

def analysis_similarity(corpus):
    print("\n" + "=" * 80)
    print(" ANALYSIS 6 — Cross-film cosine similarity map")
    print("=" * 80)

    titles = [d["title"] for d in corpus]
    categories = [d["category"] for d in corpus]
    texts = [d["clean"] for d in corpus]

    vec = TfidfVectorizer(
        max_features=15000, ngram_range=(1, 2), stop_words="english"
    )
    mat = vec.fit_transform(texts)
    sim = cosine_similarity(mat)

    sim_df = pd.DataFrame(sim, index=titles, columns=titles).round(3)

    pairs = []
    n = len(titles)
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((sim[i, j], titles[i], titles[j],
                          categories[i], categories[j]))
    pairs.sort(reverse=True)

    print("\n  Full similarity matrix:\n")
    print(sim_df.to_string())

    print("\n  Top 10 most similar film pairs:")
    for score, a, b, ca, cb in pairs[:10]:
        cross = "" if ca == cb else " ← cross-category"
        print(f"    {score:.3f}  {a}  ↔  {b}{cross}")

    print("\n  Bottom 5 most dissimilar pairs:")
    for score, a, b, ca, cb in pairs[-5:]:
        print(f"    {score:.3f}  {a}  ↔  {b}")


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    for resource, pkg in [("tokenizers/punkt_tab", "punkt_tab"),
                           ("tokenizers/punkt", "punkt"),
                           ("sentiment/vader_lexicon", "vader_lexicon")]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(pkg, quiet=True)

    corpus = load_corpus()
    print(f"Loaded {len(corpus)} transcripts.")

    analysis_tfidf(corpus)
    analysis_emotions(corpus)
    analysis_lexicon_words(corpus)
    analysis_extreme_sentences(corpus)
    analysis_similarity(corpus)

    print("\n" + "=" * 80)
    print(" DONE — all analyses complete.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
