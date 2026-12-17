"""Count which games are recommended by the players who recommend my favourites.

Run from the repository folder, once, after downloading the full dataset:
    python code/prepare_picks.py

Input:  data/raw/recommendations.csv (2.0 GB, 41 million reviews; not in the
        repository, download it from the Kaggle page named in data/README.md)
Output: data/picks_cooccurrence.csv (small, in the repository), read by
        code/picks.py

Columns of the output:
    fav_app_id  one of my favourites
    app_id      another game
    n_both      players who recommend both games (count)
    n_fav       players who recommend the favourite (count)
    n_app       players who recommend the other game (count)
Only pairs with n_both >= MIN_BOTH are kept.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from model import Tee  # noqa: E402
from picks import FAVOURITES  # noqa: E402

RAW = D.ROOT / "data" / "raw" / "recommendations.csv"
OUT = D.ROOT / "data" / "picks_cooccurrence.csv"
LOG = D.ROOT / "results" / "prepare_picks_output.txt"
CHUNK = 2_000_000    # rows read at a time (count)
MIN_BOTH = 20        # smallest number of shared players kept (count)


N_READ = [0]         # all reviews read in the last pass (count)


def chunks():
    """Positive reviews only, three columns, in chunks."""
    N_READ[0] = 0
    for c in pd.read_csv(RAW, usecols=["app_id", "is_recommended", "user_id"],
                         chunksize=CHUNK, dtype={"app_id": "int32", "user_id": "int32"}):
        N_READ[0] += len(c)
        yield c.loc[c["is_recommended"], ["app_id", "user_id"]]


def main():
    sys.stdout = Tee(LOG)
    if not RAW.exists():
        sys.exit(f"Missing {RAW}; see data/README.md")
    t0 = time.time()
    favs = list(FAVOURITES)
    bit = {a: 1 << k for k, a in enumerate(favs)}

    # Pass 1: players per favourite (as a bit mask) and positive reviews per game
    mask = {}
    n_app = pd.Series(dtype="int64")
    n_rows = n_pos = 0
    for c in chunks():
        n_pos += len(c)
        n_app = n_app.add(c["app_id"].value_counts(), fill_value=0)
        f = c[c["app_id"].isin(favs)]
        for a, u in zip(f["app_id"], f["user_id"]):
            mask[u] = mask.get(u, 0) | bit[a]
    print(f"Pass 1: {N_READ[0]} reviews, {n_pos} positive reviews, {len(mask)} players recommend at least one favourite "
          f"({time.time() - t0:.0f} s)")

    # Pass 2: games recommended by those players, counted per favourite
    masks = pd.Series(mask, name="mask")
    parts = []
    for c in chunks():
        c = c[c["user_id"].isin(masks.index)]
        parts.append(c.assign(mask=c["user_id"].map(masks)).groupby(["mask", "app_id"]).size())
    pair = pd.concat(parts).groupby(level=["mask", "app_id"]).sum()
    rows = []
    for (m, app), n in pair.items():
        for a in favs:
            if m & bit[a] and app != a:
                rows.append((a, app, int(n)))
    out = (pd.DataFrame(rows, columns=["fav_app_id", "app_id", "n_both"])
           .groupby(["fav_app_id", "app_id"], as_index=False)["n_both"].sum())
    out = out[out["n_both"] >= MIN_BOTH]
    out["n_fav"] = out["fav_app_id"].map(n_app).astype(int)
    out["n_app"] = out["app_id"].map(n_app).astype(int)
    out.sort_values(["fav_app_id", "n_both"], ascending=[True, False]).to_csv(OUT, index=False)
    print(f"Pass 2: {len(out)} pairs with >= {MIN_BOTH} shared players saved to {OUT.name} "
          f"({time.time() - t0:.0f} s)")
    for a, name in FAVOURITES.items():
        print(f"  {name}: {int(n_app.get(a, 0))} players recommend it")


if __name__ == "__main__":
    main()
