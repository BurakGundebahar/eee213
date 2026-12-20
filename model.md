---
title: How well will a Steam game be received?
kicker: "02 · Data and model · regression"
lead: "Predicting the share of positive user reviews of a Steam game from its store-page features, and comparing linear regression, a decision tree and k-nearest neighbours against a dummy baseline."
---

Every number on this page is printed by `python code/model.py` (about 30 s); the full output is in
[results/model_output.txt](https://github.com/BurakGundebahar/eee213/blob/main/results/model_output.txt).
The extra section at the end is printed by `python code/picks.py`.

**Task.** Regression. **Target:** `positive_ratio`, the share of positive user reviews of a game on
Steam, in %. **Error metric:** mean absolute error (MAE) in percentage points (pp).

## 1. Data card

| Question | Answer |
|---|---|
| Dataset | *Game Recommendations on Steam*, A. Kozyriev, Kaggle (files dated 14 Aug 2024, downloaded 17 Dec 2026). I found it myself; it is not the Week 9 data. |
| Creators and purpose | Collected by A. Kozyriev from the public Steam Store pages, for building game recommendation systems. |
| Licence and citation | **CC0 1.0 (public domain):** reuse and redistribution allowed without conditions; credited anyway, see [Sources](code.html#sources). |
| Files used | `games.csv` (one row per product: release date, platforms, rating, positive ratio, number of reviews, price) and `games_metadata.json` (store tags). `recommendations.csv` (41,154,794 reviews) is used only for the extra section. |
| One row | One product on the Steam Store (a game or an add-on). |
| Size; missing values | 50,872 rows × 13 columns; 0 missing values; 0 duplicate `app_id`; 1,244 products without any tag. |
| Collection conditions | Release dates 1997-06-30 to 2023-10-24; prices in US $; reviews per product from 10 to 7,494,460 (count), median 49. |
| Known issues | Games and add-ons are mixed (no type column); 920 popular games have an empty tag list; some paid games have price 0 $ (see EDA). |
| Not suitable for | Games released after October 2023; predicting how one *player* will rate a game (one row is a whole game, not a player). |

The data are not an EEE quantity; the instructor approved this dataset for the project.

## 2. Exploratory data analysis: decisions

<figure>
<img src="figures/target_hist.png" alt="Histogram of positive_ratio for the kept games">
<figcaption><b>Figure 1.</b> Target distribution for the 17,265 kept games (count against positive reviews, %): skewed towards high values, mean 79.15 %, median 83 %, sd 15.15 pp, so most games are well received and poorly received games are rare. Data: Kozyriev, Kaggle, CC0.</figcaption>
</figure>

1. **Keep games with at least 100 reviews (count).** With fewer reviews the ratio is noisy: its sd is
   20.3 pp below 50 reviews and 11.7 pp above 5,000 reviews.
2. **Drop 90 soundtrack rows**, because they are music add-ons, not games.
3. **Drop 920 games with an empty tag list**, because their store metadata are missing in the source
   (median 10,558 reviews, mostly popular games; 917 of them also have price 0 $).
4. **Treat price 0 $ without the "Free to Play" tag as missing** (1,013 rows): it is filled with the
   training median inside the pipeline, with an extra missing-indicator feature.
5. **Drop the column `rating`**, because it is a label computed from the target and would leak it.
6. **Use `price_original`, not `price_final` or `discount`**, because those are sale prices of the
   scrape day.

After these decisions 17,265 rows remain (33.9 % of the raw rows). Features (28): `price_usd` ($),
`release_year`, `log10_reviews` (log of the review count), `n_tags` (count), the platform flags
`win`, `mac`, `linux`, `steam_deck`, and 0/1 flags for the 20 most frequent tags in the training rows.
The strongest single correlations with the target are weak: tag "2D" r = +0.217, `n_tags` r = +0.214,
`log10_reviews` r = +0.180.

## 3. Split rule and random seed

Random 80 / 20 split with seed 42: **13,812 training rows, 3,453 test rows.** Model choices use
5-fold cross-validation on the training rows only (shuffle seed 0). The test rows are used once, after
all choices.

## 4. Models, baseline and results

- **Dummy:** always predicts the training mean (`DummyRegressor`).
- **Linear regression:** imputer → `StandardScaler` → `LinearRegression`, fixed settings, cross-validated.
- **Decision tree** (my Week 10 method): imputer → `DecisionTreeRegressor` (seed 0), grid search over
  `max_depth` ∈ {2, 4, 6, 8, 10, 15, 20, 30} and `min_samples_leaf` ∈ {10, 20, 50, 100, 200}.
- **k-nearest neighbours:** imputer → `StandardScaler` → `KNeighborsRegressor`, grid search over
  k ∈ {5, 10, 20, 40, 80, 160, 320}.

Each model is one scikit-learn pipeline, so the imputer and scaler are refitted inside every fold.
Every chosen value lies inside its searched range.

| Model | Hyperparameters (chosen by CV) | CV MAE (pp), mean ± sd | Test MAE (pp) |
|---|---|---:|---:|
| Dummy (training mean) | – | 11.83 ± 0.08 | 11.71 |
| Linear regression | fixed settings | 10.49 ± 0.11 | 10.41 |
| Decision tree | max_depth = 20, min_samples_leaf = 50 | 10.62 ± 0.13 | 10.49 |
| **k-NN (chosen)** | **k = 20** | **10.47 ± 0.10** | **10.40** |

**Chosen model:** k-NN with k = 20, because it has the lowest CV MAE; the test set was not used for
the choice. It is **not clearly better** than linear regression: the CV difference is 0.021 pp, less
than one fold sd (0.10 pp).

- **Claim:** store-page features predict how well a game is received better than the mean does.
  **Evidence:** test MAE 10.40 pp for k-NN against 11.71 pp for the dummy, 11.1 % lower.
  **Limitation:** the gain is small; a typical prediction is still about 10 pp away from the true ratio.

The chosen model can be tried on any game, in the browser, on the [Try the model](try.md) page.

## 5. Diagnostics

### Learning curve

<figure>
<img src="figures/learning_curve.png" alt="Learning curve of the k-NN model: training and validation MAE against training rows">
<figcaption><b>Figure 2.</b> Learning curve of k-NN (k = 20), 5-fold CV on the training rows: MAE (pp) against training rows (count). Validation MAE falls from 10.99 to 10.47 pp; the training MAE stays high (9.95 pp at 11,049 rows) and the gap is only 0.52 pp, so the model is limited by bias, not variance.</figcaption>
</figure>

More rows help little (−0.12 pp over the last doubling). The features do not carry enough
information; better features would help more than more data.

### Residual analysis

<figure>
<img src="figures/residuals.png" alt="Residuals of the k-NN model against the true positive ratio on the test games">
<figcaption><b>Figure 3.</b> Residual (true − predicted, pp) against the true positive ratio (%) on the 3,453 test games, k-NN. The strong upward trend shows that predictions are pulled towards the mean: poorly received games are over-predicted, very well received games under-predicted.</figcaption>
</figure>

| True positive ratio | Games (count) | Mean residual (pp) | MAE (pp) |
|---|---:|---:|---:|
| 0–50 % | 191 | −34.05 | 34.05 |
| 50–70 % | 555 | −13.42 | 13.66 |
| 70–80 % | 699 | −2.15 | 5.78 |
| 80–90 % | 1,056 | +5.54 | 6.73 |
| 90–100 % | 952 | +11.21 | 11.22 |

By number of reviews the MAE falls from 11.43 pp (100–500 reviews) to 8.03 pp (5,000 or more), so
popular games are predicted better.

### Permutation importance and ablation

<figure>
<img src="figures/permutation_importance.png" alt="Bar chart of the ten most important features by permutation importance">
<figcaption><b>Figure 4.</b> Permutation importance of k-NN on the test games, 10 repeats, seed 0: increase in test MAE (pp) when one feature is shuffled; bars show mean ± sd. The review count (0.217 pp) matters most, followed by single tags such as "Puzzle" (0.159 pp) and "Anime" (0.147 pp).</figcaption>
</figure>

Ablation (k-NN, same k, CV MAE on training rows):

| Feature group removed | CV MAE (pp) |
|---|---:|
| None (all features kept) | 10.47 ± 0.10 |
| All tag features (20 tags and `n_tags`) | 11.26 ± 0.05 |
| Popularity (`log10_reviews`) | 10.63 ± 0.13 |
| Release year | 10.59 ± 0.08 |
| Price (`price_usd`) | 10.50 ± 0.08 |
| Platforms (`win`, `mac`, `linux`, `steam_deck`) | 10.46 ± 0.10 |

- **Claim:** the tags carry most of the information. **Evidence:** without them the CV MAE rises from
  10.47 to 11.26 pp, close to the dummy (11.83 pp); no single tag dominates in the permutation test.
  **Limitation:** importance shows what the model relies on, not what makes a game good.
- **Limitation of the whole model:** it uses only store-page facts, not gameplay, so it cannot tell a
  great 2D puzzle game from a poor one with the same tags; this is why errors are largest for games
  below 50 % (MAE 34.05 pp).

## Extra: Burak's Picks

A Letterboxd-style idea: *players who recommend my favourite game also recommend…* For each of my five
favourites, `code/picks.py` ranks the other games by the cosine similarity of their sets of
recommending players, $$n_{both}/\sqrt{n_{fav}\,n_{app}}$$, counted from the 41,154,794 reviews (35,304,398 of them positive) by `code/prepare_picks.py`
(positive reviews only; at least 500 recommending players; add-ons, soundtracks and titles that start
with the same two words as a favourite are left out).

| My favourite | Players who recommend it (count) | Top three suggestions (similarity) |
|---|---:|---|
| The Witcher 3: Wild Hunt | 193,139 | The Witcher 2 (0.081), Cyberpunk 2077 (0.077), Red Dead Redemption 2 (0.064) |
| ARK: Survival Evolved | 127,100 | ATLAS (0.042), The Forest (0.042), Rust (0.036) |
| Stardew Valley | 62,453 | Terraria (0.041), Don't Starve Together (0.035), Starbound (0.033) |
| The Binding of Isaac: Rebirth | 111,313 | Enter the Gungeon (0.054), The Legend of Bum-Bo (0.045), Hollow Knight (0.043) |
| Devil May Cry 3 Special Edition | 1,133 | DmC: Devil May Cry (0.047), Bayonetta (0.024), Resident Evil Revelations (0.022) |

This is a demonstration, not an evaluated model: it has no test set and no error metric, so it is not
part of the comparison above. Its main weakness is popularity: very widely owned games (Bloons TD 6
appears in the top 10 of three favourites) can rank high for almost any favourite.
