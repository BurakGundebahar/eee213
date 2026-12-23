"""EEE213 Week 10 method: a regression tree on the power-plant (CCPP) data.

Run from the repository folder:
    python lab/w10.py

Prints every number on the Week 10 slides (slides/week10-decision-tree.pdf) and saves
the output to lab/w10_output.txt. Same data and split as the Week 9 lab (lab/w09.py):
training set = first 7,654 rows, test set = last 1,914 rows. Settings are chosen by
5-fold cross-validation on the training rows; the test rows are used once, at the end.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "lab" / "w10_output.txt"
N_TRAIN = 7654                       # first rows = training set (count)
FEATURES = ["AT", "V", "AP", "RH"]   # degC, cm Hg, mbar, %
UNITS = {"AT": "degC", "V": "cm Hg", "AP": "mbar", "RH": "%"}
CV_SEED = 0                          # shuffle of the CV folds
TREE_SEED = 0                        # order in which equal splits are tried
DEPTHS = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40]
LEAVES = [1, 2, 5, 10, 20, 50]
SCORING = "neg_mean_absolute_error"


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.c = sys.__stdout__

    def write(self, s):
        self.c.write(s)
        self.f.write(s)

    def flush(self):
        self.c.flush()
        self.f.flush()


def split_mse(x, y, threshold):
    """Mean squared error when each side of the threshold predicts its own mean [MW^2]."""
    left = x <= threshold
    return (left.sum() * y[left].var() + (~left).sum() * y[~left].var()) / len(y)


def best_split(x, y):
    """Try every threshold halfway between neighbouring values; return (threshold, MSE)."""
    v = np.unique(x)
    cand = (v[:-1] + v[1:]) / 2
    scores = [split_mse(x, y, t) for t in cand]
    i = int(np.argmin(scores))
    return float(cand[i]), float(scores[i])


def main():
    sys.stdout = Tee(OUT)
    df = pd.read_csv(ROOT / "data" / "ccpp.csv")
    X, y = df[FEATURES], df["PE"]
    X_tr, X_te, y_tr, y_te = X[:N_TRAIN], X[N_TRAIN:], y[:N_TRAIN], y[N_TRAIN:]
    seen = set(df[:N_TRAIN].apply(tuple, axis=1))
    repeats = int(df[N_TRAIN:].apply(tuple, axis=1).isin(seen).sum())
    print(f"Training rows: {len(X_tr)}, test rows: {len(X_te)}; test rows that also appear in the training rows: {repeats}")

    print("\n=== First split, found by trying every threshold ===")
    print(f"MSE before any split: {y_tr.var(ddof=0):.1f} MW^2 (every hour predicted as {y_tr.mean():.2f} MW)")
    for f in FEATURES:
        t, m = best_split(X_tr[f].to_numpy(), y_tr.to_numpy())
        print(f"  best split on {f}: <= {t:.2f} {UNITS[f]}, MSE {m:.1f} MW^2")

    print("\n=== Small tree, max_depth = 2 (drawn on the slides) ===")
    small = DecisionTreeRegressor(max_depth=2, random_state=TREE_SEED).fit(X_tr, y_tr)
    t = small.tree_

    def walk(i, depth):
        pad = "  " * depth
        if t.children_left[i] < 0:
            print(f"{pad}leaf: {t.value[i][0][0]:.1f} MW, {t.n_node_samples[i]} hours")
            return
        name = FEATURES[t.feature[i]]
        print(f"{pad}{name} <= {t.threshold[i]:.2f} {UNITS[name]}? ({t.n_node_samples[i]} hours)")
        walk(t.children_left[i], depth + 1)
        walk(t.children_right[i], depth + 1)

    walk(0, 0)
    print(f"Test MAE of this small tree: {np.abs(y_te - small.predict(X_te)).mean():.2f} MW")

    cv = KFold(5, shuffle=True, random_state=CV_SEED)
    print("\n=== Depth against error (min_samples_leaf = 1, 5-fold CV) ===")
    print(f"{'max_depth':>9} {'train MAE [MW]':>15} {'CV MAE [MW]':>12}")
    for d in DEPTHS:
        r = cross_validate(DecisionTreeRegressor(max_depth=d, random_state=TREE_SEED), X_tr, y_tr, cv=cv,
                           scoring=SCORING, return_train_score=True)
        print(f"{d:>9} {abs(r['train_score'].mean()):>15.2f} {-r['test_score'].mean():>12.2f}")

    print("\n=== Grid search ===")
    s = GridSearchCV(DecisionTreeRegressor(random_state=TREE_SEED),
                     {"max_depth": DEPTHS, "min_samples_leaf": LEAVES}, cv=cv, scoring=SCORING,
                     n_jobs=-1).fit(X_tr, y_tr)
    i = s.best_index_
    folds = np.array([-s.cv_results_[f"split{k}_test_score"][i] for k in range(5)])
    best = s.best_estimator_
    print(f"Searched max_depth in {DEPTHS} and min_samples_leaf in {LEAVES}")
    print(f"Best: max_depth = {s.best_params_['max_depth']}, min_samples_leaf = {s.best_params_['min_samples_leaf']}; "
          f"CV MAE {folds.mean():.2f} ± {folds.std(ddof=1):.2f} MW; {best.get_n_leaves()} leaves")

    print("\n=== Test set ===")
    base = np.abs(y_te - y_tr.mean()).mean()
    a, b = np.polyfit(X_tr["AT"], y_tr, 1)
    line = np.abs(y_te - (a * X_te["AT"] + b)).mean()
    tree = np.abs(y_te - best.predict(X_te)).mean()
    print(f"Baseline (training mean): test MAE {base:.2f} MW")
    print(f"Straight line from AT (Week 9): test MAE {line:.2f} MW")
    print(f"Decision tree: test MAE {tree:.2f} MW, {(1 - tree / base) * 100:.0f} % lower than the baseline")
    print("Importance (share of the MSE reduction): "
          + ", ".join(f"{f} {v:.3f}" for f, v in zip(FEATURES, best.feature_importances_)))

    hot = pd.DataFrame([[45.0, 70.0, 1010.0, 60.0]], columns=FEATURES)
    print("\n=== A tree cannot extrapolate ===")
    print(f"Highest AT in the training rows: {X_tr['AT'].max():.2f} degC")
    for at in (35.0, 45.0, 60.0):
        hot["AT"] = at
        print(f"  AT = {at:.0f} degC (V 70 cm Hg, AP 1010 mbar, RH 60 %): tree {best.predict(hot)[0]:.1f} MW, "
              f"line {a * at + b:.1f} MW")
    print(f"\nPython {sys.version.split()[0]}, NumPy {np.__version__}, pandas {pd.__version__}, "
          f"scikit-learn {sklearn.__version__}")


if __name__ == "__main__":
    main()
