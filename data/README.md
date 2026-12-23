# Data

## games.csv and games_metadata.json: Steam games (used by the project)

- **Source:** A. Kozyriev, "Game Recommendations on Steam," Kaggle, 2024.
  https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam
  (files dated 14 Aug 2024, downloaded 17 Dec 2026; collected from the public Steam Store pages)
- **Licence:** CC0 1.0 Universal (public domain dedication). Reuse and redistribution are allowed
  without conditions; the source is credited anyway. The files are unchanged copies from the
  downloaded archive.
- **games.csv:** one row per product (game or add-on), 50,872 rows. Columns: `app_id`, `title`,
  `date_release`, `win`, `mac`, `linux`, `rating`, `positive_ratio` [%], `user_reviews` [count],
  `price_final` [$], `price_original` [$], `discount` [%], `steam_deck`.
- **games_metadata.json:** one JSON object per line: `app_id`, `description`, `tags` (list of store tags).
- **Target:** `positive_ratio`, the share of positive user reviews [%].
- **Features used:** `price_original` [$], release year, log10 of `user_reviews`, number of tags,
  `win`, `mac`, `linux`, `steam_deck`, and 0/1 flags for the 200 most frequent tags. Filters and
  decisions: see the model page and `code/data.py`.

## picks_cooccurrence.csv (derived, for Burak's Picks)

Made by `python code/prepare_picks.py` from `recommendations.csv` of the same Kaggle dataset
(41,154,794 reviews, 2.0 GB, CC0 1.0). That file is **not** in the repository because of its size.
To rebuild: download the archive from the Kaggle page above, extract `recommendations.csv` into
`data/raw/`, and run the script. Columns: `fav_app_id`, `app_id`, `n_both`, `n_fav`, `n_app`
(numbers of recommending players, counts).

## ccpp.csv: Combined Cycle Power Plant (Week 9 lab only, not used by the project)

- **Source:** P. Tüfekci and H. Kaya, *Combined Cycle Power Plant*, UCI Machine Learning Repository,
  2014. https://doi.org/10.24432/C5002N
- **Licence:** Creative Commons Attribution 4.0 International (CC BY 4.0); converted from XLSX to CSV.
- Used only by `lab/w09.py` and `lab/w10.py`.
