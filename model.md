---
title: How well will a Steam game be received?
kicker: "02 · Data and model · regression"
lead: "Predicting the share of positive user reviews of a Steam game from its store-page features, and comparing linear regression, a decision tree and k-nearest neighbours against a dummy baseline."
---

Every number on this page is printed by `python code/model.py` (about 2 minutes); the full output is in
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
| One row | One product on the Steam Store (a game, an add-on or a tool). |
| Size; missing values | 50,872 rows × 13 columns; 0 missing values; 0 duplicate `app_id`; 1,244 products without any tag. |
| Collection conditions | Release dates 1997-06-30 to 2023-10-24; prices in US $; reviews per product from 10 to 7,494,460 (count), median 49. |
| Known issues | Games, add-ons and tools are mixed (no type column); 920 popular games have an empty tag list; some paid games have price 0 $ (see EDA). |
| Not suitable for | Games released after October 2023; predicting how one *player* will rate a game (one row is a whole game, not a player). |

The data are not an EEE quantity; the instructor approved this dataset for the project.

## 2. Exploratory data analysis: decisions

<figure>
<img src="figures/target_hist.png" alt="Histogram of positive_ratio for the kept games">
<figcaption><b>Figure 1.</b> Target distribution for the 17,041 kept games (count against positive reviews, %): skewed towards high values, mean 79.16 %, median 83 %, sd 15.16 pp, so most games are well received and poorly received games are rare. Data: Kozyriev, Kaggle, CC0.</figcaption>
</figure>

1. **Keep games with at least 100 reviews (count).** With fewer reviews the ratio is noisy: its sd is
   20.3 pp below 50 reviews and 11.7 pp above 5,000 reviews.
2. **Drop 90 soundtrack rows**, because they are music add-ons, not games.
3. **Drop 920 games with an empty tag list**, because their store metadata are missing in the source
   (median 10,558 reviews, mostly popular games; 917 of them also have price 0 $).
4. **Drop 224 tools and devices** such as Blender, 3DMark and Steam Controller: products with the tag
   Utilities, Software or Hardware among their first eight tags. Games *about* software (Software Inc.)
   carry these tags further down and stay in.
5. **Treat price 0 $ without the "Free to Play" tag as missing** (977 rows): it is filled with the
   training median inside the pipeline, with an extra missing-indicator feature.
6. **Drop the column `rating`**, because it is a label computed from the target and would leak it.
7. **Use `price_original`, not `price_final` or `discount`**, because those are sale prices of the
   scrape day.

After these decisions 17,041 rows remain (33.5 % of the raw rows). Features: eight store facts,
`price_usd` ($), `release_year`, `log10_reviews` (log of the review count), `n_tags` (count) and the
platform flags `win`, `mac`, `linux`, `steam_deck`, plus one 0/1 flag for each of the most frequent
tags in the training rows. The strongest single correlations with the target are weak: tag "2D"
r = +0.217, `n_tags` r = +0.214, tag "Cute" r = +0.188.

## 3. Split rule and random seed

Random 80 / 20 split with seed 42: **13,632 training rows, 3,409 test rows.** Every choice (settings,
number of tags, model) uses 5-fold cross-validation on the training rows only (shuffle seed 0).

## 4. Models, baseline and results

- **Dummy:** always predicts the training mean (`DummyRegressor`).
- **Linear regression:** imputer → `StandardScaler` → `LinearRegression`, no settings to search.
- **Decision tree** (my Week 10 method): imputer → `DecisionTreeRegressor` (seed 0), grid search over
  `max_depth` ∈ {5, 10, 15, 20, 30} and `min_samples_leaf` ∈ {10, 20, 50, 100}.
- **k-nearest neighbours:** imputer → `StandardScaler` → `KNeighborsRegressor`, grid search over
  k ∈ {5, 10, 20, 40, 80}.

Each model is one scikit-learn pipeline, so the imputer and scaler are refitted inside every fold. The
**number of tag features** is searched for every model too, over {10, 20, 50, 100, 200, 300}:

<figure>
<img src="figures/tag_count.png" alt="CV MAE of the three models against the number of tag features">
<figcaption><b>Figure 2.</b> CV MAE (pp) against the number of tag features (count), each model with its best settings. Linear regression improves from 10.51 pp with 20 tags to 10.03 pp with 200 and then stays level. k-NN gets worse beyond 20 tags: with many features the distances between games become dominated by tags that do not matter.</figcaption>
</figure>

| Model | Chosen by CV | CV MAE (pp), mean ± sd | Test MAE (pp) |
|---|---|---:|---:|
| Dummy (training mean) | – | 11.88 ± 0.24 | 11.63 |
| **Linear regression (chosen)** | **200 tags** | **10.03 ± 0.22** | **9.87** |
| Decision tree | 100 tags, max_depth = 20, min_samples_leaf = 50 | 10.49 ± 0.23 | 10.30 |
| k-NN | 20 tags, k = 20 | 10.51 ± 0.20 | 10.33 |

Every chosen value lies inside its searched range.

**Chosen model:** linear regression with 200 tags, because it has the lowest CV MAE. It is 0.46 pp
better than the next model, about two fold sds, and better in all 5 folds. The number of tags matters
less: 100 tags are only 0.038 pp worse.

- **Claim:** store-page features predict how well a game is received better than the mean does.
  **Evidence:** test MAE 9.87 pp for linear regression against 11.63 pp for the dummy, 15.1 % lower.
  **Limitation:** the gain is modest; 61 % of the test games are predicted within 10 pp.
- **Limitation of the test:** this is the second version of the comparison. The first one (20 tags for
  every model, tools not removed) chose k-NN with a test MAE of 10.40 pp, and test errors for larger tag
  counts were looked at before this version was made. The new split shares most games with the old one,
  so the test set is not completely unseen. The choice above rests on the CV column alone.

A straight line is not bounded: 18 of the 3,409 test predictions are above 100 % (at most 106.5 %). The
errors above use them as they are; the [Try the model](try.md) page cuts them at 100 %.

## 5. Diagnostics

### Learning curve

<figure>
<img src="figures/learning_curve.png" alt="Learning curve of the linear regression: training and validation MAE against training rows">
<figcaption><b>Figure 3.</b> Learning curve of the linear regression, 5-fold CV on the training rows: MAE (pp) against training rows (count). Validation MAE falls from 11.16 to 10.03 pp and training MAE levels off at 9.86 pp; the final gap is only 0.17 pp, so the model is limited by bias, not variance.</figcaption>
</figure>

More rows would help little: from 5,296 to 10,905 rows the validation MAE falls by only 0.12 pp. Better
features would help more than more games.

### Residual analysis

<figure>
<img src="figures/residuals.png" alt="Residuals of the linear regression against the true positive ratio on the test games">
<figcaption><b>Figure 4.</b> Residual (true − predicted, pp) against the true positive ratio (%) on the 3,409 test games. The upward trend shows that predictions stay close to the mean: poorly received games are over-predicted, very well received games under-predicted.</figcaption>
</figure>

| True positive ratio | Games (count) | Mean residual (pp) | MAE (pp) |
|---|---:|---:|---:|
| 0–50 % | 169 | −33.95 | 33.95 |
| 50–70 % | 566 | −13.06 | 13.24 |
| 70–80 % | 661 | −1.95 | 5.48 |
| 80–90 % | 1,026 | +4.70 | 6.72 |
| 90–100 % | 987 | +9.45 | 10.02 |

By number of reviews the MAE falls from 10.88 pp (100–500 reviews) to 7.55 pp (5,000 or more), so
popular games are predicted better.

### What the model learned

<figure>
<img src="figures/tag_effects.png" alt="Bar chart of the eight tags that raise and the eight that lower the prediction most">
<figcaption><b>Figure 5.</b> Tag effects of the linear regression: change of the prediction (pp) when a game has the tag and all other features stay the same; the eight highest and eight lowest of 200, error bars show the sd over the five training folds. "Classic" adds 4.29 pp, "Massively Multiplayer" takes away 6.90 pp.</figcaption>
</figure>

<figure>
<img src="figures/permutation_importance.png" alt="Bar chart of the ten most important features by permutation importance">
<figcaption><b>Figure 6.</b> Permutation importance on the test games, 10 repeats, seed 0: increase in test MAE (pp) when one feature is shuffled; mean ± sd. The review count (0.780 pp) matters most, then the number of tags (0.427 pp) and the release year (0.304 pp). Each single tag matters little.</figcaption>
</figure>

Ablation (same model, CV MAE on training rows):

| Feature group removed | CV MAE (pp) |
|---|---:|
| None (all features kept) | 10.03 ± 0.22 |
| All tag features (200 flags and `n_tags`) | 11.38 ± 0.21 |
| Popularity (`log10_reviews`) | 10.39 ± 0.21 |
| Release year | 10.11 ± 0.21 |
| Platforms (`win`, `mac`, `linux`, `steam_deck`) | 10.06 ± 0.22 |
| Price (`price_usd`) | 10.05 ± 0.22 |

- **Claim:** the tags together carry most of the information. **Evidence:** without them the CV MAE rises
  from 10.03 to 11.38 pp, close to the dummy (11.88 pp). **Limitation:** an effect shows what the model
  relies on, not a cause: adding the tag "Classic" to a game would not make players like it.
- **Limitation of the whole model:** it uses only store-page facts, not gameplay, so it cannot tell a
  great 2D puzzle game from a poor one with the same tags; this is why errors are largest for games
  below 50 % (MAE 33.95 pp). The number of reviews is known only after release, so this is not a forecast
  for a game that is not out yet.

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
