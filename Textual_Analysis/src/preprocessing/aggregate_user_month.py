import pandas as pd


def aggregate_user_month(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate post-level Reddit data into user-month timelines.
    """

    # Safety checks
    required_cols = {"author", "year_month", "text", "token_count"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    grouped = (
        df.groupby(["author", "year_month"])
        .agg(
            text=("text", lambda x: " ".join(x)),
            num_posts=("text", "count"),
            total_tokens=("token_count", "sum"),
            first_post_time=("created_utc", "min"),
            last_post_time=("created_utc", "max"),
        )
        .reset_index()
    )

    # Sort for temporal coherence
    grouped = grouped.sort_values(
        by=["author", "year_month"]
    ).reset_index(drop=True)

    return grouped
