import pandas as pd
import re
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, Set, Iterable, Tuple


TOKEN_PATTERN = re.compile(r"[a-zA-Z']+")

def tokenize(text: str) -> Iterable[str]:
    """
    Lowercase tokenization using compiled regex.
    """
    return TOKEN_PATTERN.findall(text.lower())

def split_lexicon(lexicon: Set[str]) -> Tuple[Set[str], Set[str]]:
    """
    Separates single-token words from multi-word phrases.
    """
    single_words = set()
    phrases = set()

    for item in lexicon:
        if " " in item:
            phrases.add(item)
        else:
            single_words.add(item)

    return single_words, phrases


def load_nrc_lexicon(path: Path) -> Dict[str, Set[str]]:
    """
    Loads NRC lexicon into:
    {word: {emotion1, emotion2, ...}}
    """
    nrc = defaultdict(set)

    with open(path, encoding="utf-8") as f:
        for line in f:
            word, emotion, value = line.strip().split()
            if value == "1":
                nrc[word].add(emotion)

    return dict(nrc)

def load_wordlist(path: Path) -> Set[str]:
    """
    Loads a wordlist (one word or phrase per line).
    Lines starting with # are ignored.
    """
    with open(path, encoding="utf-8") as f:
        return {
            w.strip().lower()
            for w in f
            if w.strip() and not w.startswith("#")
        }

SELF_FOCUS_REGEX = re.compile(
    r"\b(i|me|my|mine|myself|i'm|i’ve|i'll|i’d)\b",
    flags=re.IGNORECASE
)


def extract_linguistic_features(
    df: pd.DataFrame,
    nrc: Dict[str, Set[str]],
    absolutist_words: Set[str],
    rumination_words: Set[str],
    hopelessness_words: Set[str],
    burdensomeness_words: Set[str],
    min_tokens: int = 5
) -> pd.DataFrame:
    """
    Extracts interpretable linguistic features from user-month text.
    One row per (author, year_month).
    Handles both single words and multi-word phrases.
    """

    # --- Split lexicons once (efficiency) ---
    abs_words, abs_phrases = split_lexicon(absolutist_words)
    rum_words, rum_phrases = split_lexicon(rumination_words)
    hop_words, hop_phrases = split_lexicon(hopelessness_words)
    bur_words, bur_phrases = split_lexicon(burdensomeness_words)

    records = []

    for row in df.itertuples(index=False):
        text = row.text.lower()
        tokens = tokenize(text)
        token_count = len(tokens)

        if token_count < min_tokens:
            continue

        counts = Counter(tokens)

        # -------- NRC emotions --------
        emotion_counts = Counter()
        for word, cnt in counts.items():
            emotions = nrc.get(word)
            if emotions:
                for emo in emotions:
                    emotion_counts[emo] += cnt

        # -------- Psychological constructs --------

        # Self-focus (regex)
        self_focus_count = len(SELF_FOCUS_REGEX.findall(text))

        # Absolutist
        absolutist_count = (
            sum(counts[w] for w in abs_words if w in counts) +
            sum(
                len(re.findall(rf"\b{re.escape(p)}\b", text))
                for p in abs_phrases
            )
        )

        # Rumination
        rumination_count = (
            sum(counts[w] for w in rum_words if w in counts) +
            sum(
                len(re.findall(rf"\b{re.escape(p)}\b", text))
                for p in rum_phrases
            )
        )

        # Hopelessness
        hopelessness_count = (
            sum(counts[w] for w in hop_words if w in counts) +
            sum(
                len(re.findall(rf"\b{re.escape(p)}\b", text))
                for p in hop_phrases
            )
        )

        # Burdensomeness
        burdensomeness_count = (
            sum(counts[w] for w in bur_words if w in counts) +
            sum(
                len(re.findall(rf"\b{re.escape(p)}\b", text))
                for p in bur_phrases
            )
        )

        records.append({
            "author": row.author,
            "year_month": row.year_month,
            "num_posts": row.num_posts,
            "total_tokens": token_count,

            # NRC ratios
            "sadness_ratio": emotion_counts.get("sadness", 0) / token_count,
            "fear_ratio": emotion_counts.get("fear", 0) / token_count,
            "anger_ratio": emotion_counts.get("anger", 0) / token_count,
            "joy_ratio": emotion_counts.get("joy", 0) / token_count,
            "negative_ratio": emotion_counts.get("negative", 0) / token_count,
            "positive_ratio": emotion_counts.get("positive", 0) / token_count,

            # Psychological ratios
            "self_focus_ratio": self_focus_count / token_count,
            "absolutist_ratio": absolutist_count / token_count,
            "rumination_ratio": rumination_count / token_count,
            "hopelessness_ratio": hopelessness_count / token_count,
            "burdensomeness_ratio": burdensomeness_count / token_count,
        })

    return pd.DataFrame.from_records(records)
