import torch
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List


# ======================================================
# Load Emotion Model (GLOBAL, ONCE)
# ======================================================

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()

ID2LABEL = model.config.id2label
EMOTION_LABELS = [ID2LABEL[i] for i in range(len(ID2LABEL))]


# ======================================================
# Crisis-Preserving Truncation
# ======================================================

def truncate_for_emotion(text: str, max_tokens: int = 128) -> str:
    """
    Preserve both beginning and ending of long posts.
    Captures breakdown / suicide-note style endings.
    """
    tokens = text.split()
    if len(tokens) <= max_tokens * 2:
        return text
    return " ".join(tokens[:max_tokens] + tokens[-max_tokens:])


# ======================================================
# Batched Emotion Inference
# ======================================================

@torch.no_grad()
def predict_emotions(texts: List[str], batch_size: int = 16) -> np.ndarray:
    """
    Predict emotion probabilities for a list of texts.
    Returns numpy array [n_texts, n_emotions].
    """
    all_outputs = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]

        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        )

        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_outputs.append(probs)

    return np.vstack(all_outputs)


# ======================================================
# Apply Emotion Model at POST LEVEL
# ======================================================

def apply_emotion_model(
    post_df: pd.DataFrame,
    min_post_tokens: int = 10
) -> pd.DataFrame:
    """
    Apply emotion model to post-level dataframe.
    Expects columns: ['author', 'created_utc', 'text'].
    """

    df = post_df.copy()
    df["token_count"] = df["text"].str.split().str.len()

    # Drop ultra-short posts (low emotional reliability)
    df = df[df["token_count"] >= min_post_tokens]

    # Crisis-aware truncation
    df["emotion_text"] = df["text"].apply(truncate_for_emotion)

    probs = predict_emotions(df["emotion_text"].tolist())

    emotion_scores = pd.DataFrame(probs, columns=EMOTION_LABELS)

    return pd.concat(
        [df.reset_index(drop=True), emotion_scores],
        axis=1
    )


# ======================================================
# Aggregate to USER–MONTH Level
# ======================================================

def aggregate_emotions_user_month(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate post-level emotions to user–month level.
    Uses token-weighted means, volatility, normalization,
    and reliability estimation.
    """

    df = df.copy()
    df["year_month"] = df["created_utc"].dt.to_period("M")

    def weighted_mean(x, w):
        return np.average(x, weights=w)

    agg = (
        df.groupby(["author", "year_month"])
        .apply(lambda g: pd.Series({
            # ---- Weighted means ----
            "sadness_mean": weighted_mean(g["sadness"], g["token_count"]),
            "fear_mean": weighted_mean(g["fear"], g["token_count"]),
            "anger_mean": weighted_mean(g["anger"], g["token_count"]),
            "joy_mean": weighted_mean(g["joy"], g["token_count"]),

            # ---- Volatility ----
            "sadness_std": g["sadness"].std(),
            "fear_std": g["fear"].std(),
            "anger_std": g["anger"].std(),

            # ---- Volume ----
            "num_posts": len(g),
            "total_tokens": g["token_count"].sum()
        }))
        .reset_index()
    )

    # --------------------------------------------------
    # Derived emotion signals
    # --------------------------------------------------

    # Emotion intensity (negative affect)
    agg["emotion_intensity"] = (
        agg["sadness_mean"] +
        agg["fear_mean"] +
        agg["anger_mean"]
    )

    # Emotion volatility (only meaningful if multiple posts exist)
    agg["emotion_volatility"] = (
        agg["sadness_std"].fillna(0) +
        agg["fear_std"].fillna(0) +
        agg["anger_std"].fillna(0)
    )

    # --------------------------------------------------
    # Reliability / confidence signal
    # --------------------------------------------------

    agg["text_reliability"] = (
        np.log1p(agg["num_posts"]) *
        np.log1p(agg["total_tokens"])
    )

    # --------------------------------------------------
    # Monthly normalization (controls population drift)
    # --------------------------------------------------

    NORM_COLS = [
        "sadness_mean",
        "fear_mean",
        "anger_mean",
        "joy_mean",
        "emotion_intensity",
        "emotion_volatility"
    ]

    for col in NORM_COLS:
        agg[col + "_z"] = (
            agg.groupby("year_month")[col]
               .transform(lambda x: (x - x.mean()) / (x.std() + 1e-6))
        )

    agg["year_month"] = agg["year_month"].dt.to_timestamp()

    return agg
