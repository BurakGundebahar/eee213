"""Try the chosen model (linear regression, 200 tags) on one game.

Run from the repository folder, for a game in the data:
    python code/predict.py --game "Half-Life 2"

for a game you describe yourself:
    python code/predict.py --price 14.99 --year 2023 --reviews 2000 --n-tags 18 \
        --platforms win,mac,steam_deck --tags "Indie,2D,Puzzle,Casual,Singleplayer"

or to reproduce the test error of the model page in a few seconds:
    python code/predict.py --check

Prints the predicted share of positive user reviews [%] and what moves it away from
the training mean [pp]. Writes no files. The model is fitted on the same training rows
as the model page (code/data.py), which takes about a second, so nothing is saved.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

PLATFORMS = D.BOOLEAN
SHOW = 10              # contributions printed (count)


def build_model():
    """Fit the chosen pipeline. Returns (model, X_train, X_test, y_train, y_test, train, test, tags)."""
    X_tr, X_te, y_tr, y_te, train, test, tags = D.load_split()
    model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                          LinearRegression()).fit(X_tr, y_tr)
    return model, X_tr, X_te, y_tr, y_te, train, test, tags


def contributions(model, X_row):
    """What each feature adds to the training mean for one row [pp]; the values sum to the prediction."""
    z = model[:-1].transform(X_row)[0]
    names = list(X_row.columns) + ["price missing"]
    c = pd.Series(model[-1].coef_ * z, index=names)
    absent = [n for n in names if n.startswith("tag_") and X_row[n].iloc[0] == 0]
    plats = D.BOOLEAN
    out = c.drop(absent + plats + ["price_usd", "price missing"])
    out["price"] = c["price_usd"] + c["price missing"]
    out["platforms"] = c[plats].sum()
    out["tags it does not have"] = c[absent].sum()
    return out


def show(model, X_row, y_mean):
    """Print the prediction and its largest contributions. Returns the prediction [%]."""
    raw = model.predict(X_row)[0]
    pred = float(np.clip(raw, 0, 100))
    print(f"\nPredicted share of positive reviews: {pred:.1f} %"
          + (f" (the formula gives {raw:.1f} %, cut to 0-100 %)" if raw != pred else ""))
    c = contributions(model, X_row)
    c = c.reindex(c.abs().sort_values(ascending=False).index)
    print(f"\nTraining mean {y_mean:.1f} %, moved by [pp]:")
    for name, v in c.head(SHOW).items():
        print(f"  {v:+6.2f}  {name.replace('tag_', 'tag: ')}")
    print(f"  {c.iloc[SHOW:].sum():+6.2f}  {max(len(c) - SHOW, 0)} smaller contributions")
    return pred


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", action="store_true", help="print the test MAE of the model page and stop")
    p.add_argument("--game", help="title (or part of it) of a game in the data")
    p.add_argument("--price", type=float, default=9.99, help="original price in US $ (default 9.99)")
    p.add_argument("--year", type=int, default=2023, help="release year (default 2023)")
    p.add_argument("--reviews", type=int, default=500, help="number of user reviews (default 500)")
    p.add_argument("--n-tags", type=int, help="number of store tags in total, 1-20 (default: number of --tags)")
    p.add_argument("--platforms", default="win", help="comma-separated: win,mac,linux,steam_deck (default win)")
    p.add_argument("--tags", default="", help='comma-separated store tags, e.g. "Indie,2D,Puzzle"')
    a = p.parse_args()

    model, X_tr, X_te, y_tr, y_te, train, test, tags = build_model()
    if a.check:
        print(f"Trained on {len(X_tr)} games, tested on {len(X_te)} games: "
              f"test MAE {mean_absolute_error(y_te, model.predict(X_te)):.2f} pp; "
              f"dummy (training mean) {(y_te - y_tr.mean()).abs().mean():.2f} pp")
        return

    if a.game:
        raw = D.load_raw()
        hits = raw[raw["title"].str.contains(a.game, case=False, regex=False)]
        exact = hits[hits["title"].str.lower() == a.game.lower()]
        hits = exact if len(exact) else hits.sort_values("user_reviews", ascending=False)
        if hits.empty:
            sys.exit(f"No game in the data matches '{a.game}'")
        g = hits.iloc[[0]]
        title, true = g["title"].iloc[0], g[D.TARGET].iloc[0]
        if D.no_tags(g).iloc[0]:
            sys.exit(f"'{title}' has no tags in the source data, so the model cannot judge it "
                     f"(true share {true} %). Describe it with --price, --year, --reviews, --tags.")
        where = ("training" if g["app_id"].iloc[0] in set(train["app_id"]) else
                 "test" if g["app_id"].iloc[0] in set(test["app_id"]) else "left out of the model")
        print(f"\nGame: {title} ({where})")
        pred = show(model, D.features(g, tags), y_tr.mean())
        print(f"\nTrue share of positive reviews: {true} %; error {true - pred:+.1f} pp (true - predicted)")
        return

    chosen = [t.strip() for t in a.tags.split(",") if t.strip()]
    unknown = [t for t in chosen if t not in tags]
    if unknown:
        print(f"Note: not among the {len(tags)} model tags, ignored: {', '.join(unknown)}")
    plats = [x.strip() for x in a.platforms.split(",") if x.strip()]
    if set(plats) - set(PLATFORMS):
        sys.exit(f"Unknown platform; use {', '.join(PLATFORMS)}")
    if a.reviews < D.MIN_REVIEWS:
        print(f"Note: the model was trained on games with at least {D.MIN_REVIEWS} reviews; this is extrapolation")
    row = pd.DataFrame([{"title": "your game", "date_release": f"{a.year}-01-01", "price_original": a.price,
                         "user_reviews": max(a.reviews, 1), "tags": chosen,
                         **{x: x in plats for x in PLATFORMS}}])
    X_row = D.features(row, tags)
    X_row["n_tags"] = min(max(a.n_tags or 0, len(chosen), 1), 20)
    show(model, X_row, y_tr.mean())


if __name__ == "__main__":
    main()
