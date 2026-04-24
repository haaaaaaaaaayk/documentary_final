# Gendered Framing in Eating Disorder Documentaries

NLP pipeline that scores documentary transcripts across five custom lexicons
(agentive language, passive framing, discipline/achievement, fragility/vulnerability,
body focus), VADER sentiment, NRC emotion profile, TF-IDF vocabulary, and
cross-film cosine similarity — grouped by gender-focus category.

## Corpus

11 documentary transcripts across three categories:

| Category | Films |
|---|---|
| female_focused | *Killing Us Softly 4*, *Life with an Eating Disorder*, *The Illusionists*, *The Journey of Anorexia — Arley's Story*, *Thin (2006)* |
| male_focused | *Bigorexia (2020)*, *I've Eaten Only Mac & Cheese*, *The Billion Dollar Black Market: Steroids*, *The Eating Disorder He Hid For 20 Years*, *Understanding Eating Disorders in Men* |
| mixed | *Body Dysmorphia: The Hidden Epidemic* |

## Setup

```bash
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab vader_lexicon
```

## Drop your transcripts

```
transcripts/
├── female_focused/   ← .txt files for female-focused films
├── male_focused/     ← .txt files for male-focused films
└── mixed/            ← .txt files for mixed/ambiguous films
```

Transcripts can be raw YouTube auto-caption exports — timestamps (`0:02`,
`1 minute, 22 seconds`), bracketed annotations (`[Music]`), chapter labels,
and non-ASCII characters are all stripped automatically before any scoring.

## Run

### Basic analysis

```bash
python analyze.py
```

Prints a category-level summary table and writes `results.csv` with one row
per transcript. Scores five lexicons and VADER sentiment.

### Deep analysis

```bash
python deep_analysis.py
```

Runs five additional analyses and prints results to stdout:

| Analysis | What it does |
|---|---|
| TF-IDF vocabulary | Top 20 terms uniquely associated with each category |
| NRC emotion profile | 10-emotion breakdown (fear, anger, trust, joy, etc.) per category and per film |
| Lexicon hit words | Which specific words from each lexicon are driving the scores |
| Extreme sentences | Top 3 highest-scoring sentences per metric per category, as readable quotes |
| Cross-film similarity | Pairwise cosine similarity matrix across all 11 films, ranked pairs |

## Output columns (`results.csv`)

| Column | Meaning |
|---|---|
| agentive | Active-voice / self-directed language |
| passive | Being-acted-upon language |
| discipline | Achievement / performance-coded words |
| fragility | Illness / vulnerability words |
| body | Appearance / body-image words |
| sentiment | VADER compound score (−1 negative → +1 positive) |

All lexicon scores are **hits per 1 000 tokens**.

## Requirements

```
nltk>=3.8
pandas>=2.0
scikit-learn
nrclex
```
