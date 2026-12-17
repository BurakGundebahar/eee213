"""EEE213 term project, model page: how well will a Steam game be received?

Run from the repository folder:
    python code/model.py

Target: positive_ratio, the share of positive user reviews of a game [%].
Error metric: mean absolute error (MAE) in percentage points [pp].
Prints every number shown on the model page and saves it to
results/model_output.txt; saves the figures to figures/.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, learning_curve
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

CV_SEED = 0          # seed of the 5-fold shuffle
MODEL_SEED = 0       # seed of the decision tree
PERM_SEED = 0        # seed of the permutation importance
N_FOLDS = 5
N_REPEATS = 10       # permutation repeats
SCORING = "neg_mean_absolute_error"

FIG_DIR = D.ROOT / "figures"
OUT = D.ROOT / "results" / "model_output.txt"

CANDIDATES = {
    "Linear regression": (
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      LinearRegression()),
        {},  # fixed settings, cross-validated without a search
    ),
    "Decision tree": (
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                      DecisionTreeRegressor(random_state=MODEL_SEED)),
        {"decisiontreeregressor__max_depth": [2, 4, 6, 8, 10, 15, 20, 30],
         "decisiontreeregressor__min_samples_leaf": [10, 20, 50, 100, 200]},
    ),
    "k-NN": (
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      KNeighborsRegressor()),
        {"kneighborsregressor__n_neighbors": [5, 10, 20, 40, 80, 160, 320]},
    ),
}


class Tee:
    """Write to the console and to a file at the same time."""

    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self.console = sys.stdout

    def write(self, s):
        self.console.write(s)
        self.file.write(s)

    def flush(self):
        self.console.flush()
        self.file.flush()


def short(params):
    """Hyperparameters without the pipeline step prefix."""
    return ", ".join(f"{k.split('__')[1]}={v}" for k, v in params.items()) or "fixed settings"


def data_card_and_eda(raw, kept, train, test, tags):
    print("=== Data card ===")
    print(f"Raw rows (games): {len(raw)}, columns in games.csv: {raw.shape[1] - 1}")
    print(f"Missing values in games.csv: {int(raw.drop(columns='tags').isna().sum().sum())}")
    print(f"Duplicate app_id: {int(raw['app_id'].duplicated().sum())}")
    print(f"Games without any tag: {int((raw['tags'].str.len() == 0).sum())}")
    print(f"Release dates: {raw['date_release'].min()} to {raw['date_release'].max()}")
    print(f"User reviews per game: min {raw['user_reviews'].min()}, "
          f"median {raw['user_reviews'].median():.0f}, max {raw['user_reviews'].max()} (count)")

    print("\n=== EDA ===")
    bands = pd.cut(raw["user_reviews"], [0, 50, 100, 500, 5000, np.inf], right=False)
    print("positive_ratio spread by number of reviews (sd in pp):")
    for band, grp in raw.groupby(bands, observed=True)[D.TARGET]:
        print(f"  reviews {band}: n = {len(grp)}, mean {grp.mean():.1f} %, sd {grp.std():.1f} pp")
    n_ost = int((D.is_soundtrack(raw) & (raw["user_reviews"] >= D.MIN_REVIEWS)).sum())
    print(f"Decision: drop {n_ost} soundtrack rows (music add-ons, not games) with >= {D.MIN_REVIEWS} reviews")
    big = raw[(raw["user_reviews"] >= D.MIN_REVIEWS) & ~D.is_soundtrack(raw)]
    nt = big[D.no_tags(big)]
    print(f"Decision: drop {len(nt)} games with an empty tag list (metadata missing in the source; "
          f"median {nt['user_reviews'].median():.0f} reviews, i.e. mostly popular games, "
          f"{int((nt['price_original'] == 0).sum())} of them also with price 0 $)")
    print(f"Decision: keep games with >= {D.MIN_REVIEWS} reviews -> {len(kept)} rows "
          f"({len(kept) / len(raw) * 100:.1f} % of raw rows)")
    miss = D.price_missing(kept)
    print(f"Decision: price 0 $ without the 'Free to Play' tag treated as missing: {int(miss.sum())} rows; "
          f"filled with the training median inside the pipeline, plus a missing-indicator feature")
    print("Decision: drop column 'rating' (a label computed from the target, would leak)")
    print("Decision: drop 'price_final' and 'discount' (sale price on the scrape day); "
          "use 'price_original' [$]")
    y = kept[D.TARGET]
    print(f"Target on kept rows: mean {y.mean():.2f} %, median {y.median():.0f} %, "
          f"sd {y.std():.2f} pp, min {y.min()} %, max {y.max()} %")
    pr = kept["price_original"].mask(miss)
    print(f"Price on kept rows (missing excluded): median {pr.median():.2f} $, max {pr.max():.2f} $")
    print(f"Split: random {int((1 - D.TEST_SIZE) * 100)} / {int(D.TEST_SIZE * 100)}, "
          f"seed {D.SPLIT_SEED}: training rows {len(train)}, test rows {len(test)}")
    print(f"Tag features: the {D.N_TAGS} most frequent tags in the training rows: " + ", ".join(tags))
    x = D.features(kept, tags)
    r = x.corrwith(y).sort_values(key=abs, ascending=False)
    print("Correlation r of each feature with positive_ratio (kept rows), strongest 8:")
    for c, v in r.head(8).items():
        print(f"  {c}: {v:+.3f}")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(y, bins=np.arange(0, 102, 2), color="0.3")
    ax.axvline(y.mean(), color="k", ls="--", lw=1, label=f"mean {y.mean():.1f} %")
    ax.set_xlabel("Positive reviews, positive_ratio (%)")
    ax.set_ylabel("Games (count)")
    ax.set_title(f"Target distribution, {len(kept)} games with >= {D.MIN_REVIEWS} reviews")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "target_hist.png", dpi=150)
    plt.close(fig)


def main():
    sys.stdout = Tee(OUT)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw = D.load_raw()
    kept = D.keep_rows(raw)
    X_tr, X_te, y_tr, y_te, train, test, tags = D.load_split()
    data_card_and_eda(raw, kept, train, test, tags)
    print(f"Features: {X_tr.shape[1]} ({', '.join(D.NUMERIC + D.BOOLEAN)} + {D.N_TAGS} tags)")

    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)

    # ---------------- Baseline and model search ----------------
    print(f"\n=== Cross-validation on the training rows: {N_FOLDS} folds, shuffle seed {CV_SEED}, "
          f"metric MAE [pp] ===")
    rows = []
    dummy = DummyRegressor(strategy="mean")
    s = -cross_val_score(dummy, X_tr, y_tr, cv=cv, scoring=SCORING)
    rows.append({"model": "Dummy (training mean)", "params": "-", "cv_mean": s.mean(),
                 "cv_sd": s.std(ddof=1), "est": dummy})
    print(f"Dummy (training mean): CV MAE {s.mean():.2f} ± {s.std(ddof=1):.2f} pp")

    for name, (pipe, grid) in CANDIDATES.items():
        search = GridSearchCV(pipe, grid, cv=cv, scoring=SCORING, n_jobs=-1).fit(X_tr, y_tr)
        i = search.best_index_
        folds = np.array([-search.cv_results_[f"split{k}_test_score"][i] for k in range(N_FOLDS)])
        print(f"{name}: {'best ' if grid else ''}{short(search.best_params_)}; "
              f"CV MAE {folds.mean():.2f} ± {folds.std(ddof=1):.2f} pp")
        for key, values in grid.items():
            best = search.best_params_[key]
            edge = best in (values[0], values[-1]) and len(values) > 1
            print(f"  searched {key.split('__')[1]} in {values}; best {best}"
                  f"{'  <- AT EDGE of range' if edge else ' (inside range)'}")
        rows.append({"model": name, "params": short(search.best_params_), "cv_mean": folds.mean(),
                     "cv_sd": folds.std(ddof=1), "est": search.best_estimator_})

    # ---------------- Choice (by CV only), then test once ----------------
    best_row = min(rows[1:], key=lambda r: r["cv_mean"])
    print(f"\nChosen model (lowest CV MAE, test set not used): {best_row['model']}")
    others = sorted(rows[1:], key=lambda r: r["cv_mean"])
    diff = others[1]["cv_mean"] - others[0]["cv_mean"]
    print(f"Next best: {others[1]['model']}, {diff:.3f} pp higher CV MAE; one fold sd of the chosen "
          f"model is {best_row['cv_sd']:.2f} pp, so the two are "
          f"{'NOT clearly different' if diff < best_row['cv_sd'] else 'different'}")

    print("\n=== Results table: same split, same folds, MAE [pp]; test set evaluated once ===")
    print(f"{'Model':<24} {'Hyperparameters':<36} {'CV MAE (mean ± sd)':>20} {'Test MAE':>9}")
    for r in rows:
        r["est"].fit(X_tr, y_tr)
        r["test"] = mean_absolute_error(y_te, r["est"].predict(X_te))
        cv_s = f"{r['cv_mean']:.2f} ± {r['cv_sd']:.2f}"
        print(f"{r['model']:<24} {r['params']:<36} {cv_s:>20} {r['test']:>9.2f}")
    dummy_test = rows[0]["test"]
    gain = (1 - best_row["test"] / dummy_test) * 100
    print(f"Chosen model test MAE {best_row['test']:.2f} pp vs dummy {dummy_test:.2f} pp "
          f"({gain:.1f} % lower)")

    model = best_row["est"]
    pred = model.predict(X_te)
    res = y_te.to_numpy() - pred

    # ---------------- Learning curve ----------------
    print("\n=== Learning curve (chosen model, CV on training rows) ===")
    sizes, tr_sc, va_sc = learning_curve(model, X_tr, y_tr, cv=cv, scoring=SCORING,
                                         train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1)
    tr_mae, va_mae = -tr_sc.mean(axis=1), -va_sc.mean(axis=1)
    print(f"{'rows':>6} {'train MAE [pp]':>15} {'validation MAE [pp]':>20}")
    for n, a, b in zip(sizes, tr_mae, va_mae):
        print(f"{n:>6} {a:>15.2f} {b:>20.2f}")
    print(f"Gap at full size: {va_mae[-1] - tr_mae[-1]:.2f} pp; "
          f"validation MAE change over the last doubling of rows: "
          f"{va_mae[-1] - va_mae[np.argmin(abs(sizes - sizes[-1] / 2))]:+.2f} pp")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(sizes, tr_mae, "o-", label="training MAE")
    ax.plot(sizes, va_mae, "s--", label="validation MAE (5-fold CV)")
    ax.axhline(rows[0]["cv_mean"], color="0.5", ls=":", label="dummy CV MAE")
    ax.set_xlabel("Training rows (count)")
    ax.set_ylabel("Mean absolute error (pp)")
    ax.set_title(f"Learning curve: {best_row['model']}")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curve.png", dpi=150)
    plt.close(fig)

    # ---------------- Residual analysis ----------------
    print("\n=== Residual analysis (chosen model, test rows; residual = true - predicted, pp) ===")
    print(f"Mean residual {res.mean():+.2f} pp, sd {res.std(ddof=1):.2f} pp")
    t = pd.DataFrame({"res": res, "true": y_te.to_numpy(), "reviews": test["user_reviews"].to_numpy()})
    print("By true positive_ratio band:")
    for band, g in t.groupby(pd.cut(t["true"], [0, 50, 70, 80, 90, 101], right=False), observed=True):
        print(f"  true {band} %: n = {len(g)}, mean residual {g['res'].mean():+.2f} pp, "
              f"MAE {g['res'].abs().mean():.2f} pp")
    print("By number of reviews:")
    for band, g in t.groupby(pd.cut(t["reviews"], [100, 500, 5000, np.inf], right=False), observed=True):
        print(f"  reviews {band}: n = {len(g)}, mean residual {g['res'].mean():+.2f} pp, "
              f"MAE {g['res'].abs().mean():.2f} pp")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.scatter(y_te, res, s=4, alpha=0.3, color="0.2")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("True positive_ratio (%)")
    ax.set_ylabel("Residual, true - predicted (pp)")
    ax.set_title(f"Residuals on {len(y_te)} test games: {best_row['model']}")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "residuals.png", dpi=150)
    plt.close(fig)

    # ---------------- Permutation importance ----------------
    print(f"\n=== Permutation importance (chosen model, test rows, {N_REPEATS} repeats, "
          f"seed {PERM_SEED}) ===")
    pi = permutation_importance(model, X_te, y_te, scoring=SCORING, n_repeats=N_REPEATS,
                                random_state=PERM_SEED, n_jobs=-1)
    imp = pd.DataFrame({"mean": pi.importances_mean, "sd": pi.importances_std},
                       index=X_te.columns).sort_values("mean", ascending=False)
    print("Increase in test MAE when the feature is shuffled [pp], top 10:")
    for f, r in imp.head(10).iterrows():
        print(f"  {f}: {r['mean']:.3f} ± {r['sd']:.3f}")
    top = imp.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(top.index, top["mean"], xerr=top["sd"], color="0.35")
    ax.set_xlabel("Increase in test MAE when shuffled (pp)")
    ax.set_title(f"Permutation importance, top 10: {best_row['model']}")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "permutation_importance.png", dpi=150)
    plt.close(fig)

    # ---------------- Ablation ----------------
    print("\n=== Ablation (chosen model, same hyperparameters, CV MAE on training rows) ===")
    groups = {
        "None (all features kept)": [],
        "All tag features": [c for c in X_tr.columns if c.startswith("tag_")] + ["n_tags"],
        "Popularity (log10_reviews)": ["log10_reviews"],
        "Price (price_usd)": ["price_usd"],
        "Release year": ["release_year"],
        "Platforms (win, mac, linux, steam_deck)": D.BOOLEAN,
    }
    for name, cols in groups.items():
        s = -cross_val_score(model, X_tr.drop(columns=cols), y_tr, cv=cv, scoring=SCORING, n_jobs=-1)
        print(f"  removed {name}: CV MAE {s.mean():.2f} ± {s.std(ddof=1):.2f} pp")

    print(f"\nPython {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, "
          f"scikit-learn {sklearn.__version__}, Matplotlib {matplotlib.__version__}")
    print(f"Run time: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
