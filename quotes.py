"""
Extract the strongest quotes from each transcript, preserving timestamps
where the source file is in YouTube auto-caption format.
"""

import os
import re
import nltk
from collections import defaultdict
from nrclex import NRCLex

from lexicons import AGENTIVE, PASSIVE, DISCIPLINE, FRAGILITY, BODY

LEXICONS = {
    "agentive": AGENTIVE,
    "passive": PASSIVE,
    "discipline": DISCIPLINE,
    "fragility": FRAGILITY,
    "body": BODY,
}

NRC_INTENSE = {"fear", "anger", "sadness", "disgust", "negative"}

TRANSCRIPTS_DIR = "transcripts"
CATEGORIES = ["female_focused", "male_focused", "mixed"]

TOP_N = 12   # quotes to surface per film


# ── timestamp helpers ─────────────────────────────────────────────────────────

TS_LINE = re.compile(r"^\s*(\d+):(\d{2})(?::(\d{2}))?\s*$")
WRITTEN_TIME = re.compile(
    r"^\s*(\d+\s*(hours?|minutes?|seconds?)\s*[,]?\s*)*\s*$",
    re.IGNORECASE
)


def parse_ts(line):
    """Return total seconds from a 'H:MM:SS' or 'M:SS' line."""
    m = TS_LINE.match(line)
    if not m:
        return None
    a, b, c = m.group(1), m.group(2), m.group(3)
    if c is not None:
        return int(a) * 3600 + int(b) * 60 + int(c)
    return int(a) * 60 + int(b)


def fmt_ts(seconds):
    if seconds is None:
        return "—"
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def is_noise_line(line):
    """True for lines that carry no spoken content."""
    stripped = line.strip()
    if not stripped:
        return True
    if TS_LINE.match(stripped):
        return True
    if re.match(r"^\d+\s*,?\s*(hours?|minutes?|seconds?)\b", stripped, re.I):
        return True
    if re.match(r"^\[(.*?)\]$", stripped):          # [Music], [applause]
        return True
    if re.match(r"^\([A-Z][A-Z\s]+\)$", stripped):  # (TYPEWRITER CLACKS)
        return True
    if re.match(r"^\*\s*Post\b", stripped):          # forum artefact
        return True
    if re.match(r"^by bunniefuu", stripped, re.I):   # forum artefact
        return True
    return False


# ── parse transcript into (ts_seconds, ts_str, text_block) chunks ────────────

def parse_transcript(raw):
    """
    Return list of (ts_seconds, ts_str, text) tuples.
    ts_seconds is None for transcripts with no timestamp markers.
    """
    lines = raw.split("\n")
    chunks = []
    current_ts = None
    current_ts_str = None
    buffer = []

    for line in lines:
        stripped = line.strip()
        ts = parse_ts(stripped) if stripped else None

        if ts is not None:
            if buffer:
                text = " ".join(buffer).strip()
                text = re.sub(r"\s+", " ", text)
                if len(text) > 15:
                    chunks.append((current_ts, current_ts_str, text))
            buffer = []
            current_ts = ts
            current_ts_str = stripped
        elif is_noise_line(stripped):
            continue
        else:
            # strip inline bracketed noise
            cleaned = re.sub(r"\[.*?\]", " ", stripped)
            cleaned = re.sub(r"\([A-Z][A-Z\s]+\)", " ", cleaned)
            cleaned = re.sub(r"[^\x20-\x7E]", "", cleaned).strip()
            if cleaned:
                buffer.append(cleaned)

    if buffer:
        text = " ".join(buffer).strip()
        if len(text) > 15:
            chunks.append((current_ts, current_ts_str, text))

    # If no timestamps found, return the whole text as one chunk
    if not chunks:
        full = " ".join(
            re.sub(r"[^\x20-\x7E]", "", l.strip())
            for l in lines if not is_noise_line(l.strip())
        )
        full = re.sub(r"\s+", " ", full).strip()
        if full:
            chunks = [(None, None, full)]

    return chunks


# ── scoring ───────────────────────────────────────────────────────────────────

def clean_for_score(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


nrc = NRCLex()


def score_chunk(text):
    """Combined lexicon + NRC emotional intensity score per 1 000 tokens."""
    cleaned = clean_for_score(text)
    tokens = nltk.word_tokenize(cleaned)
    n = max(len(tokens), 1)

    # lexicon hits
    lex_hits = 0
    for terms in LEXICONS.values():
        for term in terms:
            if " " in term:
                lex_hits += cleaned.count(term)
            else:
                lex_hits += tokens.count(term)

    # NRC intensity
    nrc.load_token_list(tokens)
    raw = nrc.raw_emotion_scores
    nrc_hits = sum(raw.get(e, 0) for e in NRC_INTENSE)

    return round((lex_hits + nrc_hits) / n * 1000, 2)


# ── sentence splitter for long no-timestamp chunks ───────────────────────────

def split_sentences(text, min_len=40):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for s in sentences:
        s = re.sub(r"^[\s,\-–—]+", "", s).strip()
        if len(s) >= min_len:
            out.append(s)
    return out if out else [text]


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    for resource, pkg in [("tokenizers/punkt_tab", "punkt_tab"),
                           ("tokenizers/punkt", "punkt")]:
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(pkg, quiet=True)

    for cat in CATEGORIES:
        cat_dir = os.path.join(TRANSCRIPTS_DIR, cat)
        if not os.path.isdir(cat_dir):
            continue

        cat_label = cat.replace("_", " ").title()
        print("\n" + "█" * 80)
        print(f"  {cat_label}")
        print("█" * 80)

        for fname in sorted(os.listdir(cat_dir)):
            if not fname.endswith(".txt"):
                continue
            path = os.path.join(cat_dir, fname)
            with open(path, encoding="utf-8", errors="ignore") as f:
                raw = f.read()

            title = re.sub(r"\s*\(.*?\)\s*\.txt$", "", fname).strip()
            chunks = parse_transcript(raw)

            has_timestamps = any(ts is not None for ts, _, _ in chunks)

            # for no-timestamp files, split the single big chunk into sentences
            if not has_timestamps and len(chunks) == 1:
                _, _, full_text = chunks[0]
                chunks = [(None, None, s) for s in split_sentences(full_text)]

            # score every chunk
            scored = []
            for ts, ts_str, text in chunks:
                if len(text.split()) < 5:
                    continue
                s = score_chunk(text)
                if s > 0:
                    scored.append((s, ts, ts_str, text))

            scored.sort(key=lambda x: (x[0], x[1] or 0), reverse=True)
            top = scored[:TOP_N]

            print(f"\n  ── {title} ──")
            if not has_timestamps:
                print("     (no timestamps in source transcript)\n")
            else:
                print()

            for rank, (score, ts, ts_str, text) in enumerate(top, 1):
                ts_display = fmt_ts(ts) if ts is not None else "—"
                display = text if len(text) <= 200 else text[:197] + "..."
                print(f"  [{rank:>2}] {ts_display:<8}  (intensity {score:.0f})")
                print(f"        {display}")
                print()


if __name__ == "__main__":
    main()
