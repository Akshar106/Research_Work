import pandas as pd
import numpy as np


def robust_normalize(series: pd.Series) -> pd.Series:
    """
    Robust normalization using median and IQR.
    Suitable for heavy-tailed risk distributions.
    """
    median = series.median()
    iqr = series.quantile(0.75) - series.quantile(0.25)

    if iqr == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)

    z = (series - median) / iqr
    z = z.clip(lower=0, upper=5)
    return z


def compute_risk_scores(
    df_ling: pd.DataFrame,
    df_emotion: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute textual mental health risk scores using
    lexical signals, normalized emotion signals,
    and reliability-aware weighting.

    Adds explicit risk components for interpretability.
    """

    # --------------------------------------------------
    # Align year_month types (CRITICAL)
    # --------------------------------------------------

    df_ling = df_ling.copy()
    df_emotion = df_emotion.copy()

    df_ling["year_month"] = df_ling["year_month"].astype(str)
    df_emotion["year_month"] = (
        df_emotion["year_month"]
        .dt.to_period("M")
        .astype(str)
    )

    df = df_ling.merge(
        df_emotion,
        on=["author", "year_month"],
        how="left"
    )

    # --------------------------------------------------
    # Handle missing emotion / reliability signals
    # --------------------------------------------------

    df["emotion_intensity_z"] = df["emotion_intensity_z"].fillna(0)
    df["emotion_volatility_z"] = df["emotion_volatility_z"].fillna(0)

    # Reliability comes from aggregation step (emotion.py)
    df["text_reliability"] = df["text_reliability"].fillna(0)

    # --------------------------------------------------
    # Lexical risk (language-based distress)
    # --------------------------------------------------

    lexical_cols = [
        "sadness_ratio",
        "fear_ratio",
        "anger_ratio",
        "self_focus_ratio",
        "absolutist_ratio",
        "rumination_ratio",
        "hopelessness_ratio",
        "burdensomeness_ratio",
    ]

    df["lexical_risk_raw"] = df[lexical_cols].sum(axis=1)
    df["lexical_risk"] = robust_normalize(df["lexical_risk_raw"])

    # --------------------------------------------------
    # Explicit risk components (Improvement 4)
    # --------------------------------------------------

    # Affective risk: emotional intensity
    df["affective_risk"] = df["emotion_intensity_z"]

    # Volatility risk: emotional instability
    df["volatility_risk"] = df["emotion_volatility_z"]

    # Cognitive risk: maladaptive thought patterns
    df["cognitive_risk_raw"] = (
        df["hopelessness_ratio"] +
        df["rumination_ratio"] +
        df["burdensomeness_ratio"]
    )
    df["cognitive_risk"] = robust_normalize(df["cognitive_risk_raw"])

    # --------------------------------------------------
    # Emotion risk (kept for backward compatibility)
    # --------------------------------------------------

    df["emotion_risk_raw"] = (
        df["emotion_intensity_z"] +
        0.5 * df["emotion_volatility_z"]
    )
    df["emotion_risk"] = robust_normalize(df["emotion_risk_raw"])

    # --------------------------------------------------
    # Reliability-aware risk weighting (UNCHANGED LOGIC)
    # --------------------------------------------------

    reliability = df["text_reliability"].copy()

    if reliability.max() > 0:
        reliability = reliability / reliability.max()
    else:
        reliability = 0

    # Original risk score (unchanged)
    df["risk_score"] = (
        reliability *
        (0.6 * df["lexical_risk"] + 0.4 * df["emotion_risk"])
    )

    # Alias for clarity in analysis
    df["total_risk"] = df["risk_score"]

    return df


def assign_risk_levels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign Low / Medium / High risk levels based on
    non-zero risk score distribution.
    """

    df = df.copy()
    non_zero = df[df["risk_score"] > 0]["risk_score"]

    if len(non_zero) == 0:
        df["risk_level"] = "Low"
        return df

    low = non_zero.quantile(0.40)
    high = non_zero.quantile(0.75)

    def label(x):
        if x == 0:
            return "Low"
        elif x < low:
            return "Low"
        elif x < high:
            return "Medium"
        else:
            return "High"

    df["risk_level"] = df["risk_score"].apply(label)
    return df


# ======================================================
# Improvement 5: Bootstrap-based risk stability
# ======================================================

def bootstrap_risk_std(
    df_posts: pd.DataFrame,
    compute_risk_fn,
    n_bootstrap: int = 20
) -> pd.DataFrame:
    """
    Estimate uncertainty of monthly risk scores by
    bootstrapping posts within each user–month.
    """

    records = []

    for (author, year_month), g in df_posts.groupby(["author", "year_month"]):
        if len(g) < 2:
            records.append({
                "author": author,
                "year_month": year_month,
                "risk_std": 0.0
            })
            continue

        risks = []
        for _ in range(n_bootstrap):
            sample = g.sample(frac=1, replace=True)
            r = compute_risk_fn(sample)["risk_score"].mean()
            risks.append(r)

        records.append({
            "author": author,
            "year_month": year_month,
            "risk_std": np.std(risks)
        })

    return pd.DataFrame(records)
