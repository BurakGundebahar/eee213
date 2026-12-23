"""Shared data loading and feature building for the Steam model.

Used by code/model.py, code/picks.py, code/predict.py and
code/export_web_model.py, so all see exactly the same rows, split and features.

Data: data/games.csv and data/games_metadata.json from
"Game Recommendations on Steam" (A. Kozyriev, Kaggle, CC0 1.0).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
GAMES = ROOT / "data" / "games.csv"
META = ROOT / "data" / "games_metadata.json"

TARGET = "positive_ratio"      # share of positive user reviews [%]
MIN_REVIEWS = 100              # keep games with at least this many reviews (count)
TEST_SIZE = 0.2                # share of kept rows held out for the test set
SPLIT_SEED = 42                # random seed of the train/test split
N_TAGS = 200                   # most frequent tags used by the chosen model (count);
                               # picked by 5-fold CV in code/model.py, which checks it
NOT_GAME_TAGS = {"Utilities", "Software", "Hardware"}  # tags of tools and devices, not games
NOT_GAME_TOP = 8               # ... only when among this many leading tags of a product (count)

NUMERIC = ["price_usd", "release_year", "log10_reviews", "n_tags"]
BOOLEAN = ["win", "mac", "linux", "steam_deck"]


def load_raw():
    """All games with their tags, before any filtering."""
    games = pd.read_csv(GAMES)
    meta = pd.read_json(META, lines=True)[["app_id", "tags"]]
    return games.merge(meta, on="app_id", how="left", validate="one_to_one")


def is_soundtrack(df):
    """Rows that are music add-ons, not games (by title)."""
    return df["title"].str.contains(r"Soundtrack|\bOST\b", case=False, regex=True)


def no_tags(df):
    """Rows whose tag list is empty: store metadata missing in the source."""
    return df["tags"].str.len() == 0


def is_tool(df):
    """Tools and devices sold on Steam (Blender, OBS Studio, Steam Controller), not games.

    Store tags are listed by votes, strongest first. Only the leading tags count, because
    games about software (Software Inc.) or with a stray vote carry these tags further down.
    """
    return df["tags"].apply(lambda t: bool(NOT_GAME_TAGS & set(t[:NOT_GAME_TOP])))


def keep_rows(df):
    """Apply the row filters stated on the model page."""
    keep = ((df["user_reviews"] >= MIN_REVIEWS) & ~is_soundtrack(df) & ~no_tags(df)
            & ~is_tool(df))
    return df[keep].reset_index(drop=True)


def price_missing(df):
    """Price 0 $ on a game without the 'Free to Play' tag: treated as missing."""
    f2p = df["tags"].apply(lambda t: "Free to Play" in t)
    return (df["price_original"] == 0) & ~f2p


def split(df):
    """Fixed random train/test split. Returns (train, test)."""
    return train_test_split(df, test_size=TEST_SIZE, random_state=SPLIT_SEED)


def top_tags(train, n=N_TAGS):
    """The n most frequent tags among the training rows only (ties: alphabetical)."""
    counts = train["tags"].explode().value_counts().rename_axis("tag").reset_index(name="n")
    counts = counts.sort_values(["n", "tag"], ascending=[False, True])
    return counts["tag"].head(n).tolist()


def features(df, tags):
    """Feature matrix X (DataFrame) for the given rows and tag list."""
    cols = {
        "price_usd": df["price_original"].mask(price_missing(df)),  # NaN = missing
        "release_year": pd.to_datetime(df["date_release"]).dt.year,
        "log10_reviews": np.log10(df["user_reviews"]),
        "n_tags": df["tags"].str.len(),
    }
    for c in BOOLEAN:
        cols[c] = df[c].astype(int)
    tag_sets = df["tags"].apply(set)
    for t in tags:
        cols["tag_" + t] = tag_sets.apply(lambda s, t=t: int(t in s))
    return pd.DataFrame(cols, index=df.index)


def load_split(n_tags=N_TAGS):
    """Kept rows, split, with features. Returns (X_train, X_test, y_train, y_test, train, test, tags)."""
    df = keep_rows(load_raw())
    train, test = split(df)
    tags = top_tags(train, n_tags)
    return (features(train, tags), features(test, tags),
            train[TARGET].astype(float), test[TARGET].astype(float),
            train, test, tags)
