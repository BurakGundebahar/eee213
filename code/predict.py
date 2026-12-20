"""Try the chosen model (k-NN, k = 20) on a game of your own.

Run from the repository folder, either for a game in the data:
    python code/predict.py --game "Half-Life 2"

or for a game you describe yourself:
    python code/predict.py --price 14.99 --year 2023 --reviews 2000 --n-tags 18 \
        --platforms win,mac,steam_deck --tags "Indie,2D,Puzzle,Casual,Singleplayer"

Prints the predicted share of positive user reviews [%] and the 20 training games
the prediction is averaged from. Writes no files.

The model is the one chosen on the model page: imputer -> StandardScaler ->
KNeighborsRegressor(k = 20), fitted on the same 13,812 training rows (code/data.py).
Fitting a k-NN model only stores the training rows, so it takes well under a second
and nothing needs to be saved between runs.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

K = 20                 # number of neighbours chosen by 5-fold CV on the model page (count)
TEST_MAE = 10.40       # test MAE of this model on the model page [pp]
PLATFORMS = ["win", "mac", "linux", "steam_deck"]


def build_model():
    """Fit the chosen pipeline on the training rows. Returns (model, X_train, y_train, train, test, X_test, tags)."""
    X_tr, X_te, y_tr, y_te, train, test, tags = D.load_split()
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          KNeighborsRegressor(n_neighbors=K))
    model.fit(X_tr, y_tr)
    return model, X_tr, y_tr, train, test, X_te, tags


def row_from_args(a, tags):
    """One feature row (DataFrame) built from the command-line description of a game."""
    chosen = [t.strip() for t in a.tags.split(",") if t.strip()] if a.tags else []
    unknown = [t for t in chosen if t not in tags]
    if unknown:
        print(f"Note: not among the 20 model tags, ignored except in --n-tags: {', '.join(unknown)}")
    n_tags = a.n_tags if a.n_tags is not None else max(len(chosen), 16)
    plats = [p.strip() for p in a.platforms.split(",") if p.strip()]
    bad = [p for p in plats if p not in PLATFORMS]
    if bad:
        sys.exit(f"Unknown platform(s): {', '.join(bad)}; use {', '.join(PLATFORMS)}")
    price = a.price
    if price == 0 and "Free to Play" not in chosen:
        print("Note: price 0 $ without the 'Free to Play' tag is treated as missing (as in training)")
        price = np.nan
    row = {"price_usd": price, "release_year": a.year, "log10_reviews": np.log10(a.reviews),
           "n_tags": n_tags}
    for p in PLATFORMS:
        row[p] = int(p in plats)
    for t in tags:
        row["tag_" + t] = int(t in chosen)
    return pd.DataFrame([row]), chosen, n_tags, plats


def show(model, X_row, y_tr, train):
    """Print the prediction and its 20 neighbours."""
    pred = model.predict(X_row)[0]
    knn = model[-1]
    dist, idx = knn.kneighbors(model[:-1].transform(X_row))
    print(f"\nPredicted share of positive reviews: {pred:.1f} %")
    print(f"Typical error of this model: about {TEST_MAE:.1f} pp (test MAE); predictions are pulled "
          f"towards the mean (79 %).")
    print(f"\nThe prediction is the mean of these {K} most similar training games:")
    print(f"{'#':>3} {'distance':>8} {'positive %':>10}  title")
    for n, (d, i) in enumerate(zip(dist[0], idx[0]), 1):
        print(f"{n:>3} {d:>8.2f} {y_tr.iloc[i]:>10.0f}  {train['title'].iloc[i]}")
    return pred


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--game", help="title (or part of it) of a game in the data")
    p.add_argument("--price", type=float, default=9.99, help="original price in US $ (default 9.99)")
    p.add_argument("--year", type=int, default=2023, help="release year (default 2023)")
    p.add_argument("--reviews", type=int, default=500, help="number of user reviews, at least 100 (default 500)")
    p.add_argument("--n-tags", type=int, help="total number of store tags, 1-20 (default: max(number of --tags, 16))")
    p.add_argument("--platforms", default="win", help="comma-separated: win,mac,linux,steam_deck (default win)")
    p.add_argument("--tags", default="", help='comma-separated store tags, e.g. "Indie,2D,Puzzle"')
    a = p.parse_args()

    model, X_tr, y_tr, train, test, X_te, tags = build_model()

    if a.game:
        raw = D.load_raw()
        kept = D.keep_rows(raw)
        hits = kept[kept["title"].str.contains(a.game, case=False, regex=False)]
        if hits.empty:
            r = raw[raw["title"].str.lower() == a.game.lower()]
            if len(r):
                r = r.iloc[0]
                why = ("its tag list is empty in the source data" if len(r["tags"]) == 0 else
                       f"it has fewer than {D.MIN_REVIEWS} reviews" if r["user_reviews"] < D.MIN_REVIEWS
                       else "it is a soundtrack")
                sys.exit(f"'{r['title']}' is in the data but was left out of the model because {why}. "
                         f"Describe it with --price, --year, --reviews, --tags instead.")
            sys.exit(f"No kept game matches '{a.game}' (the model uses games with at least "
                     f"{D.MIN_REVIEWS} reviews and a tag list).")
        exact = hits[hits["title"].str.lower() == a.game.lower()]
        g = (exact if len(exact) else hits.sort_values("user_reviews", ascending=False)).iloc[[0]]
        if len(hits) > 1 and not len(exact):
            print(f"{len(hits)} matches; using the one with most reviews. Others: "
                  f"{', '.join(hits['title'].head(6).tolist())}{' ...' if len(hits) > 6 else ''}")
        app = g["app_id"].iloc[0]
        in_train = app in set(train["app_id"])
        print(f"\nGame: {g['title'].iloc[0]} ({'training' if in_train else 'test'} row)")
        if in_train:
            print("This game is in the training rows, so it is its own nearest neighbour and the "
                  "prediction is optimistic. Test games give a fair check.")
        pred = show(model, D.features(g, tags), y_tr, train)
        true = g[D.TARGET].iloc[0]
        print(f"\nTrue share of positive reviews: {true:.0f} %; error {true - pred:+.1f} pp")
        return

    if a.reviews < D.MIN_REVIEWS:
        sys.exit(f"--reviews must be at least {D.MIN_REVIEWS}: the model was trained only on such games")
    X_row, chosen, n_tags, plats = row_from_args(a, tags)
    print(f"\nYour game: price {a.price:.2f} $, released {a.year}, {a.reviews} reviews, {n_tags} tags, "
          f"platforms {', '.join(plats) or 'none'}; model tags: "
          f"{', '.join(t for t in chosen if t in tags) or 'none'}")
    if not 1997 <= a.year <= 2023:
        print("Note: the training games were released 1997-2023; other years are extrapolation.")
    show(model, X_row, y_tr, train)


if __name__ == "__main__":
    main()
