"""EEE213 term project, model page: how well will a Steam game be received?

Run from the repository folder:
    python code/model.py

Target: positive_ratio, the share of positive user reviews of a game [%].
Error metric: mean absolute error (MAE) in percentage points [pp].
Three models (linear regression, decision tree, k-NN) and a dummy; the number of tag
features is searched with cross-validation like any other setting.
Prints every number shown on the model page and saves it to
results/model_output.txt; saves the figures to figures/.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import sklearn
from sklearn.base import clone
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
import style as S  # noqa: E402

CV_SEED = 0          # seed of the 5-fold shuffle
MODEL_SEED = 0       # seed of the decision tree
PERM_SEED = 0        # seed of the permutation importance
N_FOLDS = 5
N_REPEATS = 10       # permutation repeats
SCORING = "neg_mean_absolute_error"
TAG_COUNTS = [10, 20, 50, 100, 200, 300]   # numbers of tag features searched for every model (count)

plt = S.use()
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
        {"decisiontreeregressor__max_depth": [5, 10, 15, 20, 30],
         "decisiontreeregressor__min_samples_leaf": [10, 20, 50, 100]},
    ),
    "k-NN": (
        make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                      KNeighborsRegressor()),
        {"kneighborsregressor__n_neighbors": [5, 10, 20, 40, 80]},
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
    tools = big[~D.no_tags(big) & D.is_tool(big)]
    print(f"Decision: drop {len(tools)} tools and devices (one of {', '.join(sorted(D.NOT_GAME_TAGS))} among "
          f"the first {D.NOT_GAME_TOP} tags), e.g. "
          + ", ".join(tools.nlargest(4, "user_reviews")["title"]))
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
    counts = train["tags"].explode().value_counts()
    print(f"Distinct tags in the training rows: {len(counts)}; the {D.N_TAGS} most frequent are on "
          f"{counts[tags].min()} to {counts[tags].max()} training games each")
    print("The 20 most frequent tags: " + ", ".join(tags[:20]))
    x = D.features(kept, tags)
    r = x.corrwith(y).sort_values(key=abs, ascending=False)
    print("Correlation r of each feature with positive_ratio (kept rows), strongest 8:")
    for c, v in r.head(8).items():
        print(f"  {c}: {v:+.3f}")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(y, bins=np.arange(0, 102, 2), color=S.INK, rwidth=0.88)
    ax.axvline(y.mean(), color=S.GOLD, lw=2.5, label=f"mean {y.mean():.1f} %")
    ax.set_xlabel("Positive reviews, positive_ratio (%)")
    ax.set_ylabel("Games (count)")
    ax.set_xlim(0, 100)
    ax.set_title("Most games are well received")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    S.save(fig, FIG_DIR / "target_hist.png")


def main():
    sys.stdout = Tee(OUT)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw = D.load_raw()
    kept = D.keep_rows(raw)
    train, test = D.split(kept)
    y_tr, y_te = train[D.TARGET].astype(float), test[D.TARGET].astype(float)
    data_card_and_eda(raw, kept, train, test, D.top_tags(train))
    # training features once, for the largest tag count; smaller counts are its first columns
    all_tags = D.top_tags(train, max(TAG_COUNTS))
    X_all = D.features(train, all_tags)
    n_base = X_all.shape[1] - len(all_tags)
    print(f"Features: {n_base} store facts ({', '.join(D.NUMERIC + D.BOOLEAN)}) + one 0/1 flag per tag")

    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)

    # ---------------- Baseline and model search ----------------
    print(f"\n=== Cross-validation on the training rows: {N_FOLDS} folds, shuffle seed {CV_SEED}, "
          f"metric MAE [pp] ===")
    dummy = DummyRegressor(strategy="mean")
    s = -cross_val_score(dummy, X_all, y_tr, cv=cv, scoring=SCORING)
    rows = [{"model": "Dummy (training mean)", "params": "-", "n_tags": 0, "cv_mean": s.mean(),
             "cv_sd": s.std(ddof=1), "est": dummy}]
    print(f"Dummy (training mean): CV MAE {s.mean():.2f} ± {s.std(ddof=1):.2f} pp")

    print(f"\n{'Model':<18} {'tags':>5}  {'best settings':<36} {'CV MAE':>14}")
    by_count = {}
    for name, (pipe, grid) in CANDIDATES.items():
        found = []
        for n in TAG_COUNTS:
            X = X_all.iloc[:, :n_base + n]
            search = GridSearchCV(pipe, grid, cv=cv, scoring=SCORING, n_jobs=-1).fit(X, y_tr)
            i = search.best_index_
            folds = np.array([-search.cv_results_[f"split{k}_test_score"][i] for k in range(N_FOLDS)])
            found.append({"model": name, "params": short(search.best_params_), "raw": search.best_params_,
                          "n_tags": n, "cv_mean": folds.mean(), "cv_sd": folds.std(ddof=1),
                          "folds": folds, "est": search.best_estimator_})
            print(f"{name:<18} {n:>5}  {found[-1]['params']:<36} {folds.mean():>7.2f} ± {folds.std(ddof=1):.2f}")
        by_count[name] = [r["cv_mean"] for r in found]
        best = min(found, key=lambda r: r["cv_mean"])
        for key, values in {**grid, "x__tag count": TAG_COUNTS}.items():
            v = best["n_tags"] if key == "x__tag count" else best["raw"][key]
            edge = v in (values[0], values[-1])
            print(f"  searched {key.split('__')[1]} in {values}; best {v}"
                  f"{'  <- AT EDGE of range' if edge else ' (inside range)'}")
        rows.append(best)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    looks = {"Linear regression": (S.GOLD, "o-"), "Decision tree": (S.GREY, "s-"), "k-NN": (S.INK, "^-")}
    for name, ys in by_count.items():
        ax.plot(TAG_COUNTS, ys, looks[name][1], color=looks[name][0], label=name)
    ax.set_xlabel("Tag features (count, most frequent first)")
    ax.set_ylabel("CV MAE (pp)")
    ax.set_xticks([n for n in TAG_COUNTS if n != 10])
    ax.set_title("More tags help linear regression and hurt k-NN")
    ax.legend()
    S.save(fig, FIG_DIR / "tag_count.png")

    # ---------------- Choice (by CV only), then test ----------------
    order = sorted(rows[1:], key=lambda r: r["cv_mean"])
    best_row = order[0]
    print(f"\nChosen model (lowest CV MAE, test set not used): {best_row['model']}, {best_row['n_tags']} tags")
    if best_row["n_tags"] != D.N_TAGS or best_row["model"] != "Linear regression":
        print("WARNING: code/data.py (N_TAGS) and code/predict.py assume another chosen model")
    diff = order[1]["cv_mean"] - best_row["cv_mean"]
    print(f"Next best model: {order[1]['model']}, {diff:.2f} pp higher CV MAE; one fold sd of the chosen "
          f"model is {best_row['cv_sd']:.2f} pp, so the two are "
          f"{'NOT clearly different' if diff < best_row['cv_sd'] else 'different'}; the chosen model is better in "
          f"{int((best_row['folds'] < order[1]['folds']).sum())} of {N_FOLDS} folds")
    c = by_count[best_row["model"]]
    k = TAG_COUNTS.index(best_row["n_tags"])
    print(f"Tag count: {TAG_COUNTS[k - 1]} tags are only {c[k - 1] - c[k]:.3f} pp worse than {TAG_COUNTS[k]}; "
          f"20 tags are {c[TAG_COUNTS.index(20)] - c[k]:.2f} pp worse")

    X_te_all = D.features(test, all_tags)
    print("\n=== Results table: same split, same folds, MAE [pp] ===")
    print(f"{'Model':<24} {'Tags':>5} {'Hyperparameters':<36} {'CV MAE (mean ± sd)':>20} {'Test MAE':>9}")
    for r in rows:
        cols = n_base + r["n_tags"]
        r["est"].fit(X_all.iloc[:, :cols], y_tr)
        r["test"] = mean_absolute_error(y_te, r["est"].predict(X_te_all.iloc[:, :cols]))
        cv_s = f"{r['cv_mean']:.2f} ± {r['cv_sd']:.2f}"
        print(f"{r['model']:<24} {r['n_tags'] or '-':>5} {r['params']:<36} {cv_s:>20} {r['test']:>9.2f}")
    dummy_test = rows[0]["test"]
    print(f"Chosen model test MAE {best_row['test']:.2f} pp vs dummy {dummy_test:.2f} pp "
          f"({(1 - best_row['test'] / dummy_test) * 100:.1f} % lower)")

    model = best_row["est"]
    X_tr = X_all.iloc[:, :n_base + best_row["n_tags"]]
    X_te = X_te_all.iloc[:, :n_base + best_row["n_tags"]]
    pred = model.predict(X_te)
    res = y_te.to_numpy() - pred
    print(f"Test predictions range from {pred.min():.1f} to {pred.max():.1f} %; "
          f"{int(((pred < 0) | (pred > 100)).sum())} of {len(pred)} lie outside 0-100 %")
    print(f"Test games predicted within 5 pp: {np.mean(np.abs(res) <= 5) * 100:.0f} %, "
          f"within 10 pp: {np.mean(np.abs(res) <= 10) * 100:.0f} %; median absolute error {np.median(np.abs(res)):.2f} pp")

    # ---------------- Learning curve ----------------
    print("\n=== Learning curve (chosen model, CV on training rows) ===")
    sizes, tr_sc, va_sc = learning_curve(model, X_tr, y_tr, cv=cv, scoring=SCORING,
                                         train_sizes=np.linspace(0.1, 1.0, 8), n_jobs=-1)
    tr_mae, va_mae = -tr_sc.mean(axis=1), -va_sc.mean(axis=1)
    print(f"{'rows':>6} {'train MAE [pp]':>15} {'validation MAE [pp]':>20}")
    for n, a, b in zip(sizes, tr_mae, va_mae):
        print(f"{n:>6} {a:>15.2f} {b:>20.2f}")
    half = np.argmin(abs(sizes - sizes[-1] / 2))
    print(f"Gap at full size: {va_mae[-1] - tr_mae[-1]:.2f} pp; validation MAE change from {sizes[half]} to "
          f"{sizes[-1]} rows: {va_mae[-1] - va_mae[half]:+.2f} pp")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.axhline(rows[0]["cv_mean"], color=S.GREY, ls=":", label="dummy, CV")
    ax.plot(sizes, va_mae, "o-", color=S.GOLD, label="validation (5-fold CV)")
    ax.plot(sizes, tr_mae, "s-", color=S.INK, label="training")
    ax.set_xlabel("Training rows (count)")
    ax.set_ylabel("MAE (pp)")
    ax.set_title("The two curves meet: more rows would help little")
    ax.legend()
    S.save(fig, FIG_DIR / "learning_curve.png")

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
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(y_te, res, s=7, alpha=0.28, color=S.INK, linewidths=0)
    ax.axhline(0, color=S.GOLD, lw=2)
    ax.text(3, 6, "under-predicted", color=S.GREY, fontsize=9)
    ax.text(3, -11, "over-predicted", color=S.GREY, fontsize=9)
    ax.set_xlabel("True positive_ratio (%)")
    ax.set_ylabel("Residual, true - predicted (pp)")
    ax.set_xlim(0, 101)
    ax.set_title(f"Poorly received games are over-predicted ({len(y_te)} test games)")
    S.save(fig, FIG_DIR / "residuals.png")

    # ---------------- Coefficients ----------------
    print("\n=== Tag effects (chosen model): change of the prediction when a game has the tag, "
          "all other features equal [pp] ===")
    names = [c[4:] for c in X_tr.columns if c.startswith("tag_")]

    def effects(m):
        """Coefficients per unit of the original 0/1 flags [pp]."""
        return (m[-1].coef_ / m[-2].scale_)[n_base:n_base + len(names)]

    full = effects(model)
    folds = np.array([effects(clone(model).fit(X_tr.iloc[a], y_tr.iloc[a])) for a, _ in cv.split(X_tr)])
    eff = pd.DataFrame({"pp": full, "sd": folds.std(axis=0, ddof=1),
                        "n": X_tr.iloc[:, n_base:].sum().to_numpy()}, index=names).sort_values("pp")
    show = pd.concat([eff.tail(8)[::-1], eff.head(8)])
    for tag, r in show.iterrows():
        print(f"  {tag:<22} {r['pp']:+6.2f} ± {r['sd']:.2f} (sd over the 5 training folds), on {r['n']:.0f} training games")
    fig, ax = plt.subplots(figsize=(7, 5))
    b = show[::-1].sort_values("pp")
    ax.barh(b.index, b["pp"], xerr=b["sd"], color=np.where(b["pp"] > 0, S.GOLD, S.INK),
            error_kw={"ecolor": S.GREY, "lw": 1.2})
    ax.axvline(0, color=S.INK, lw=0.9)
    ax.set_xlabel("Change of the prediction when the game has the tag (pp)")
    ax.set_title("Tags that raise and lower the prediction most")
    ax.grid(axis="y", visible=False)
    S.save(fig, FIG_DIR / "tag_effects.png")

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
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(top.index.str.replace("tag_", "tag: "), top["mean"], xerr=top["sd"], color=S.INK,
            error_kw={"ecolor": S.GOLD, "lw": 2})
    ax.set_xlabel("Increase in test MAE when shuffled (pp)")
    ax.set_title("Features the model relies on most")
    ax.grid(axis="y", visible=False)
    S.save(fig, FIG_DIR / "permutation_importance.png")

    # ---------------- Ablation ----------------
    print("\n=== Ablation (chosen model, CV MAE on training rows) ===")
    groups = {
        "None (all features kept)": [],
        "All tag features (flags and n_tags)": [c for c in X_tr.columns if c.startswith("tag_")] + ["n_tags"],
        "Popularity (log10_reviews)": ["log10_reviews"],
        "Release year": ["release_year"],
        "Price (price_usd)": ["price_usd"],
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
