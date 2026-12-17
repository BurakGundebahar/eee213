"""EEE213 term project, extra: "Burak's Picks", a Letterboxd-style game suggestion.

Run from the repository folder:
    python code/picks.py

"Players who recommend my favourite also recommend ...": for each of my five
favourite games it ranks the other games by the cosine similarity of their sets
of recommending players,

    similarity = n_both / sqrt(n_fav * n_app),

counted in data/picks_cooccurrence.csv (made by code/prepare_picks.py from the
41 million reviews). Add-ons, soundtracks and titles starting with the same two words as a
favourite are left out (title rules). Saves the output to results/picks_output.txt.

This is a demonstration, not an evaluated recommender: it has no test set and
no error metric, so it is not part of the model comparison.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from model import Tee  # noqa: E402

COOC = D.ROOT / "data" / "picks_cooccurrence.csv"
OUT = D.ROOT / "results" / "picks_output.txt"

# My five favourite games: Steam app_id -> short name
FAVOURITES = {
    292030: "The Witcher 3: Wild Hunt",
    346110: "ARK: Survival Evolved",
    413150: "Stardew Valley",
    250900: "The Binding of Isaac: Rebirth",
    6550: "Devil May Cry 3 Special Edition",
}
SHOW = 3            # suggestions listed per favourite (count)
MIN_APP = 500       # a suggestion needs at least this many recommending players (count)
ADDON = re.compile(r" - |DLC|Pack|Bundle|Season Pass|Expansion|Soundtrack|\bOST\b", re.IGNORECASE)


def series_key(title):
    """First two words of the title without 'the', lower case, letters and digits only."""
    words = [w for w in re.sub(r"[^a-z0-9 ]", "", title.lower()).split() if w != "the"]
    return " ".join(words[:2])


def main():
    sys.stdout = Tee(OUT)
    games = D.load_raw().set_index("app_id")
    co = pd.read_csv(COOC)
    co["similarity"] = co["n_both"] / np.sqrt(co["n_fav"] * co["n_app"])

    fav_keys = {series_key(games.loc[a, "title"]) for a in FAVOURITES}
    print("=== Burak's Picks: players who recommend my favourite also recommend ===")
    print(f"Similarity: n_both / sqrt(n_fav * n_app), positive reviews only; "
          f"suggestions need >= {MIN_APP} recommending players; "
          f"add-ons, soundtracks and titles that start with the same two words as a favourite left out\n")

    for app_id, name in FAVOURITES.items():
        fav = games.loc[app_id]
        c = co[co["fav_app_id"] == app_id].copy()
        n_fav = int(c["n_fav"].iloc[0])
        c["title"] = c["app_id"].map(games["title"])
        c = c[c["title"].notna() & (c["n_app"] >= MIN_APP) & ~c["app_id"].isin(FAVOURITES)]
        c = c[~c["title"].str.contains(ADDON) & ~c["title"].map(series_key).isin(fav_keys)]
        c = c.sort_values("similarity", ascending=False)
        print(f"{name} ({fav['date_release'][:4]}): {fav[D.TARGET]} % positive on Steam, "
              f"{n_fav} recommending players in the dataset")
        for _, r in c.head(SHOW).iterrows():
            g = games.loc[r["app_id"]]
            print(f"  -> {r['title']} ({g['date_release'][:4]}): similarity {r['similarity']:.3f}; "
                  f"{r['n_both']} shared players = {r['n_both'] / n_fav * 100:.1f} % of this "
                  f"favourite's players; {g[D.TARGET]} % positive on Steam")
        print()

    # Games suggested for more than one favourite
    tops = pd.concat([
        co[(co["fav_app_id"] == a) & (co["n_app"] >= MIN_APP)]
        .assign(title=lambda d: d["app_id"].map(games["title"]))
        .dropna(subset=["title"])
        .loc[lambda d: ~d["title"].str.contains(ADDON) & ~d["title"].map(series_key).isin(fav_keys)
             & ~d["app_id"].isin(FAVOURITES)]
        .nlargest(10, "similarity")
        for a in FAVOURITES
    ])
    both = tops.groupby("title")["fav_app_id"].nunique().sort_values(ascending=False)
    both = both[both >= 2]
    print("In the top 10 of two or more favourites: "
          + (", ".join(f"{t} ({n})" for t, n in both.items()) if len(both) else "none"))


if __name__ == "__main__":
    main()
