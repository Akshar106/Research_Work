import pandas as pd
from pathlib import Path


def load_rmhd_raw(root_dir: str) -> pd.DataFrame:
    """
    Load RMHD raw Reddit data from year/month/subreddit CSV structure.
    """
    root = Path(root_dir)
    all_dfs = []

    csv_files = list(root.rglob("*.csv"))

    if not csv_files:
        raise ValueError("No CSV files found in RMHD directory.")

    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path)
            df["source_file"] = csv_path.name
            all_dfs.append(df)
        except Exception as e:
            print(f"Skipping {csv_path}: {e}")

    df = pd.concat(all_dfs, ignore_index=True)
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    Minimal, research-safe cleaning.
    """
    df = df.copy()

    # Standardize column names
    df.columns = [c.lower() for c in df.columns]

    required = {"author", "created_utc", "selftext", "title", "subreddit"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Merge title + selftext
    df["selftext"] = df["selftext"].fillna("")
    df["title"] = df["title"].fillna("")
    df["text"] = (df["title"] + " " + df["selftext"]).str.strip()

    # Drop empty or deleted posts
    df = df[df["text"].ne("")]
    df = df[~df["text"].isin(["[deleted]", "[removed]"])]

    # Convert timestamp
    df["created_utc"] = pd.to_datetime(df["created_utc"], unit="s", errors="coerce")
    df = df.dropna(subset=["created_utc"])

    # Create year-month
    df["year_month"] = df["created_utc"].dt.to_period("M").astype(str)

    # Light whitespace normalization
    df["text"] = df["text"].str.replace(r"\s+", " ", regex=True)

    # Token count
    df["token_count"] = df["text"].str.split().str.len()

    # Drop ultra-short noise posts
    df = df[df["token_count"] >= 5]


    return df


def load_and_clean_rmhd(root_dir: str) -> pd.DataFrame:
    df = load_rmhd_raw(root_dir)
    df = basic_cleaning(df)
    return df
