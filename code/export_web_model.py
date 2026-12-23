"""Export the chosen model (linear regression, 200 tags) for the "Try the model" page.

Run from the repository folder:
    python code/export_web_model.py

Writes assets/model.json with
- the model: intercept and one coefficient per unit of each unscaled feature, so that
      prediction = intercept + sum(coefficient * feature)      [%]
  and the training mean of each feature (to show what moves a prediction away from the mean);
- every product in games.csv except soundtracks, for the search box and the similar games.

Check: the script recomputes the predictions from the exported numbers only, the way the
page does, and compares them with scikit-learn on every test row.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from predict import build_model  # noqa: E402

OUT = D.ROOT / "assets" / "model.json"
DIGITS = 8        # significant digits of the exported numbers (count)


def product_list(raw, train, test, tags):
    """[title, positive %, status, price $, year, reviews, tags in total, platform bits, [tag numbers]].

    status: 0 training game, 1 test game, 2 no tags in the data, 3 fewer than 100 reviews,
    4 tool or device. Tag numbers keep the store order (most votes first).
    """
    train_ids, test_ids = set(train["app_id"]), set(test["app_id"])
    pos = {t: i for i, t in enumerate(tags)}
    g = raw[~D.is_soundtrack(raw)].sort_values(["user_reviews", "app_id"], ascending=[False, True])
    year = pd.to_datetime(g["date_release"]).dt.year
    plat = sum(g[c].astype(int) * 2**b for b, c in enumerate(D.BOOLEAN))
    tool = D.is_tool(g)
    out = []
    for app, title, y, price, yr, rev, tg, pl, tl in zip(
            g["app_id"], g["title"], g[D.TARGET], g["price_original"], year, g["user_reviews"],
            g["tags"], plat, tool):
        status = (0 if app in train_ids else 1 if app in test_ids else 2 if not tg else 4 if tl else 3)
        out.append([title, int(y), status, round(float(price), 2), int(yr), int(rev), len(tg), int(pl),
                    [pos[t] for t in tg if t in pos]])
    return out


def page_prediction(doc, g):
    """Prediction for one product from the exported numbers only, as assets/try.js computes it [%]."""
    _, _, _, price, year, reviews, n_tags, plat, tag_ids = g
    missing = price == 0 and doc["tags"].index("Free to Play") not in tag_ids
    x = [doc["price_median"] if missing else price, year, np.log10(reviews), n_tags]
    x += [(plat >> b) & 1 for b in range(len(D.BOOLEAN))]
    c = doc["coef"]
    k = len(x)
    return (doc["intercept"] + sum(a * b for a, b in zip(c, x)) + sum(c[k + i] for i in tag_ids)
            + c[-1] * missing)


def main():
    model, X_tr, X_te, y_tr, y_te, train, test, tags = build_model()
    imp, sc, lin = model[0], model[1], model[2]
    assert list(imp.indicator_.features_) == [0], "only price_usd should have a missing indicator"
    coef = lin.coef_ / sc.scale_
    num = lambda v: float(f"{v:.{DIGITS}g}")  # noqa: E731
    doc = {
        "tags": tags,
        "tag_games": [int(v) for v in X_tr[["tag_" + t for t in tags]].sum()],
        "n_train": len(X_tr),
        "price_median": float(imp.statistics_[0]),
        "intercept": float(lin.intercept_ - (coef * sc.mean_).sum()),
        "coef": [num(v) for v in coef],
        "mean": [num(v) for v in sc.mean_],
        "train_mean": num(y_tr.mean()),
        "test_mae": round(float((y_te - model.predict(X_te)).abs().mean()), 2),
        "max_reviews": int(train["user_reviews"].max()),
        "games": product_list(D.load_raw(), train, test, tags),
        "note": "Exported by code/export_web_model.py from A. Kozyriev's Steam dataset (Kaggle, CC0 1.0).",
    }

    # ---- check: predictions from the exported numbers vs scikit-learn ----
    mine = np.array(sorted(page_prediction(doc, g) for g in doc["games"] if g[2] == 1))
    ref = np.sort(model.predict(X_te))
    print(f"Test rows: {len(ref)}; largest difference between the page's method and scikit-learn: "
          f"{np.abs(mine - ref).max():.1e} pp; test MAE {doc['test_mae']:.2f} pp")

    st = pd.Series([g[2] for g in doc["games"]]).value_counts()
    print(f"Search list: {len(doc['games'])} products (training {st[0]}, test {st[1]}, "
          f"no tags in the data {st[2]}, fewer than {D.MIN_REVIEWS} reviews {st[3]}, tools and devices {st[4]})")
    OUT.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"Saved {OUT.relative_to(D.ROOT).as_posix()} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
