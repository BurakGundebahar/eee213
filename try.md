---
title: Try the model
kicker: "05 · The chosen k-NN model, running in your browser"
lead: "Describe a Steam game, or start from any of the about 50,000 games in the data, and the model from the model page predicts its share of positive user reviews. It also shows the 20 training games the prediction is averaged from."
---

<div id="tryapp" class="tryapp" data-model="{{ '/assets/model.json' | relative_url }}">

<div class="try-start">
  <label for="t-game"><b>Start from a game in the data</b> (optional; search <span id="t-count">50,000</span> games, most reviewed first)</label>
  <div class="try-search">
    <input id="t-game" placeholder="Type a title, e.g. Half-Life 2…" autocomplete="off" role="combobox" aria-controls="t-hits" aria-autocomplete="list">
    <ul id="t-hits" class="try-hits" role="listbox" hidden></ul>
  </div>
  <button type="button" id="t-reset">Clear</button>
</div>

<div class="try-grid">
  <form id="t-form" class="try-form" autocomplete="off">
    <fieldset>
      <legend>Store page</legend>
      <label>Original price ($) <input type="number" id="t-price" min="0" max="300" step="0.01" value="9.99"></label>
      <label>Release year <input type="number" id="t-year" min="1997" max="2030" step="1" value="2023"></label>
      <label>User reviews (count) <input type="number" id="t-reviews" min="100" max="10000000" step="1" value="500"></label>
      <label>Store tags in total (1–20) <input type="number" id="t-ntags" min="1" max="20" step="1" value="16"></label>
    </fieldset>
    <fieldset>
      <legend>Platforms</legend>
      <div class="try-checks" id="t-plats"></div>
    </fieldset>
    <fieldset>
      <legend>Tags (the 20 tags the model knows)</legend>
      <div class="try-checks" id="t-tags"></div>
    </fieldset>
  </form>

  <div class="try-out" aria-live="polite">
    <div class="kicker">Predicted positive reviews</div>
    <div class="try-big" id="t-pred">…</div>
    <div class="try-bar"><span class="band" id="t-band"></span><span class="mark" id="t-mark"></span><span class="truemark" id="t-truemark" hidden></span></div>
    <div class="try-scale"><span>0 %</span><span>50 %</span><span>100 %</span></div>
    <p id="t-true" class="try-true" hidden></p>
    <p class="note" id="t-notes"></p>
    <p class="note">The shaded band is ± 10.4 pp, the model's test MAE. Predictions are pulled towards the
    training mean (79 %), so games far below or above it are predicted less extreme than they are.</p>
  </div>
</div>

<h2>The 20 nearest training games</h2>
<p class="note">k-NN averages the positive-review share of the 20 training games whose standardized features
are closest (Euclidean distance) to the game above.</p>
<table class="try-nn">
  <thead><tr><th>#</th><th>Training game</th><th>Positive (%)</th><th>Distance</th></tr></thead>
  <tbody id="t-nn"><tr><td colspan="4">Loading the model…</td></tr></tbody>
</table>

</div>

<script src="{{ '/assets/try.js' | relative_url }}?v=2"></script>

## How this page works

`python code/export_web_model.py` fits the chosen pipeline (median imputer with a missing-price indicator →
`StandardScaler` → `KNeighborsRegressor`, k = 20) on the same 13,812 training rows as the model page and
writes the imputer median, the scaler mean and scale, the raw training rows and a search list of every
game in `games.csv` except soundtracks (49,964 games) to `assets/model.json` (3.7 MB). This page rebuilds the 29 features in the same way, scales them and averages
the 20 nearest rows. The script checks the method against scikit-learn: on all 3,453 test rows the
predictions agree exactly, and the test MAE is 10.40 pp in both.

**Which games the search finds.** Every game is marked: *training game* (one of the 13,812 rows the model
learned from; it is left out of its own neighbours, so its prediction is a fair leave-one-out estimate),
*test game* (one of the 3,453 held-out games), or *left out* of the model: 31,650 games with fewer than
100 reviews, and 1,049 games whose tag list is empty in the data. Many of the most popular games are in
that last group (for example Terraria, Stardew Valley, Hollow Knight, Elden Ring); for them, tick the tags
the game has on Steam yourself. Games released after October 2023 are not in the data at all; describe them
with the form.

Rules carried over from training: a price of 0 $ without the *Free to Play* tag counts as missing and is
replaced by the training median; review counts below 100 and years after 2023 are outside the training data (the page warns); tags other than
the 20 listed only enter through *Store tags in total*.

The same prediction from the command line, with the neighbours printed:

```
python code/predict.py --game "Half-Life 2"
python code/predict.py --price 14.99 --year 2023 --reviews 2000 --n-tags 18 --platforms win,mac,steam_deck --tags "Indie,2D,Puzzle,Casual,Singleplayer"
```
