"""Export the chosen model (k-NN, k = 20) for the "Try the model" page of the site.

Run from the repository folder:
    python code/export_web_model.py

Writes assets/model.json: the imputer median, the scaler mean and scale, the 20 model
tags, and the raw features, targets and titles of the 13,812 training rows and the
3,453 test rows. The page (try.md) rebuilds the same features, scales them with the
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
        "test": pack(X_te, test[D.TARGET], test, tags),
        "train_mean": float(y_tr.mean()),
        "note": "Exported by code/export_web_model.py from the Kozyriev Steam dataset (Kaggle, CC0 1.0).",
    }

    # ---- check: plain-NumPy k-NN from the exported numbers vs scikit-learn ----
    mean, scale = np.array(doc["mean"]), np.array(doc["scale"])
    A = (features_np(doc["train"], median, tags) - mean) / scale
    B = (features_np(doc["test"], median, tags) - mean) / scale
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
    print(f"Saved {OUT.relative_to(D.ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
