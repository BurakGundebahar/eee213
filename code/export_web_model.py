"""Export the chosen model (k-NN, k = 20) for the "Try the model" page of the site.

Run from the repository folder:
    python code/export_web_model.py

Writes assets/model.json: the imputer median, the scaler mean and scale, the 20 model
tags, the raw features, targets and titles of the 13,812 training rows, and a search
list of every game in games.csv except soundtracks (about 50,000), each marked as a
training game, a test game, or a game left out of the model (no tags or fewer than
100 reviews). The page (try.md) rebuilds the same features, scales them with the
exported mean and scale and averages the 20 nearest training rows, so it predicts
in the browser without a server.

Check: the script recomputes the k-NN prediction in plain NumPy from the exported
numbers, the same way the page does, and compares it with scikit-learn on every test
row.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from predict import K, build_model  # noqa: E402

OUT = D.ROOT / "assets" / "model.json"


def pack(X, y, rows, tags):
    """Compact raw features: [price or null, year, reviews, n_tags, platform bits, tag bits]."""
    plat = (X["win"] + 2 * X["mac"] + 4 * X["linux"] + 8 * X["steam_deck"]).astype(int)
    tagbits = sum(X["tag_" + t].astype(int) * (1 << i) for i, t in enumerate(tags))
    out = []
    for i in range(len(X)):
        price = X["price_usd"].iloc[i]
        out.append([None if np.isnan(price) else round(float(price), 2),
                    int(X["release_year"].iloc[i]), int(rows["user_reviews"].iloc[i]),
                    int(X["n_tags"].iloc[i]), int(plat.iloc[i]), int(tagbits.iloc[i])])
    return {"x": out, "y": [int(v) for v in y], "title": rows["title"].tolist()}


def search_list(raw, train, test, tags):
    """Every non-soundtrack game: [title, positive %, status, training index, price, year, reviews, n_tags, platform bits, tag bits].

    status: 0 training row, 1 test row, 2 left out (empty tag list), 3 left out (fewer than 100 reviews).
    price is the raw original price; the page applies the same missing-price rule as training.
    """
    train_pos = {a: i for i, a in enumerate(train["app_id"])}
    test_ids = set(test["app_id"])
    g = raw[~D.is_soundtrack(raw)].sort_values("user_reviews", ascending=False)
    year = pd.to_datetime(g["date_release"]).dt.year
    plat = (g["win"].astype(int) + 2 * g["mac"].astype(int) + 4 * g["linux"].astype(int)
            + 8 * g["steam_deck"].astype(int))
    tag_sets = g["tags"].apply(set)
    bits = sum(tag_sets.apply(lambda s, t=t: int(t in s)) * (1 << i) for i, t in enumerate(tags))
    out = []
    for k, (_, r) in enumerate(g.iterrows()):
        a = r["app_id"]
        status = (0 if a in train_pos else 1 if a in test_ids
                  else 2 if len(r["tags"]) == 0 else 3)
        out.append([r["title"], int(r[D.TARGET]), status, train_pos.get(a, -1),
                    round(float(r["price_original"]), 2), int(year.iloc[k]), int(r["user_reviews"]),
                    len(r["tags"]), int(plat.iloc[k]), int(bits.iloc[k])])
    return out


def features_np(packed, median, tags):
    """Rebuild the 29 imputed features from the packed rows, as the page does."""
    rows = []
    for price, year, reviews, n_tags, plat, bits in packed["x"]:
        f = [median if price is None else price, year, np.log10(reviews), n_tags]
        f += [(plat >> b) & 1 for b in range(4)]
        f += [(bits >> i) & 1 for i in range(len(tags))]
        f.append(1 if price is None else 0)          # missing-price indicator
        rows.append(f)
    return np.array(rows, dtype=float)


def main():
    model, X_tr, y_tr, train, test, X_te, tags = build_model()
    imp, sc = model[0], model[1]
    assert list(imp.indicator_.features_) == [0], "only price_usd should have a missing indicator"
    median = float(imp.statistics_[0])

    doc = {
        "k": K,
        "tags": tags,
        "price_median": median,
        "mean": sc.mean_.tolist(),
        "scale": sc.scale_.tolist(),
        "train": pack(X_tr, y_tr, train, tags),
        "games": search_list(D.load_raw(), train, test, tags),
        "train_mean": float(y_tr.mean()),
        "note": "Exported by code/export_web_model.py from the Kozyriev Steam dataset (Kaggle, CC0 1.0).",
    }

    # ---- check: plain-NumPy k-NN from the exported numbers vs scikit-learn ----
    mean, scale = np.array(doc["mean"]), np.array(doc["scale"])
    A = (features_np(doc["train"], median, tags) - mean) / scale
    B = (features_np(pack(X_te, test[D.TARGET], test, tags), median, tags) - mean) / scale
    ya = np.array(doc["train"]["y"], dtype=float)
    d2 = (B ** 2).sum(1)[:, None] + (A ** 2).sum(1)[None, :] - 2 * B @ A.T
    order = np.argsort(d2, axis=1, kind="stable")[:, :K]
    mine = ya[order].mean(1)
    ref = model.predict(X_te)
    diff = np.abs(mine - ref)
    y_te = test[D.TARGET].to_numpy(dtype=float)
    print(f"Test rows: {len(ref)}; rows where the page's method differs from scikit-learn: "
          f"{(diff > 1e-9).sum()} (largest difference {diff.max():.3f} pp)")
    print(f"Test MAE: scikit-learn {np.abs(y_te - ref).mean():.3f} pp, page method "
          f"{np.abs(y_te - mine).mean():.3f} pp")

    OUT.write_text(json.dumps(doc, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    st = pd.Series([g[2] for g in doc["games"]]).value_counts().sort_index()
    print(f"Search list: {len(doc['games'])} games (training {st.get(0, 0)}, test {st.get(1, 0)}, "
          f"left out for an empty tag list {st.get(2, 0)}, left out for fewer than 100 reviews {st.get(3, 0)})")
    print(f"Saved {OUT.relative_to(D.ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
