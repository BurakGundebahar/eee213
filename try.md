---
title: Try the model
kicker: "05 · The chosen model, running in your browser"
lead: "Pick a Steam game or describe one. The linear regression from the model page predicts its share of positive reviews, shows what drives the prediction, and lists games with similar tags."
---

<div id="tryapp" class="tryapp" data-model="{{ '/assets/model.json' | relative_url }}">

<div class="try-start" id="t-start">
  <label for="t-game">Search <span id="t-count">49,964</span> Steam products</label>
  <div class="try-search">
    <input id="t-game" disabled placeholder="The Witcher 2, Bastion, Hades…" autocomplete="off" role="combobox" aria-expanded="false" aria-controls="t-hits" aria-autocomplete="list">
    <ul id="t-hits" class="try-hits" role="listbox" aria-label="Matching products" hidden></ul>
  </div>
  <button type="button" id="t-reset">Start over</button>
</div>

<div class="try-grid">
  <div class="try-left">
  <div class="try-out">
    <div class="kicker">Predicted positive reviews</div>
    <div class="try-big" id="t-pred" aria-live="polite">…</div>
    <div class="try-bar"><span class="band" id="t-band"></span><span class="mark" id="t-mark"></span><span class="truemark" id="t-truemark" hidden></span></div>
    <div class="try-scale"><span>0 %</span><span>50 %</span><span>100 %</span></div>
    <p id="t-true" class="try-true" hidden></p>
    <p class="note" id="t-notes"></p>
    <h3>What moves it from the mean (79.1 %), in pp</h3>
    <ul class="try-why" id="t-why"></ul>
  </div>
  <div class="try-like">
    <h3>Games with similar tags</h3>
    <p class="note">With their share of positive reviews. Select one to load it.</p>
    <ol class="try-sim" id="t-sim"></ol>
  </div>
  </div>

  <form id="t-form" class="try-form" autocomplete="off">
    <fieldset class="facts">
      <legend>Store page</legend>
      <label>Original price ($) <input type="number" id="t-price" min="0" max="300" step="0.01"></label>
      <label>Release year <input type="number" id="t-year" min="1997" max="2030" step="1"></label>
      <label>User reviews (count) <input type="number" id="t-reviews" min="1" max="10000000" step="1"></label>
      <label>Tags in total (1–20) <input type="number" id="t-ntags" min="1" max="20" step="1"></label>
    </fieldset>
    <fieldset>
      <legend>Platforms</legend>
      <div class="try-checks" id="t-plats"></div>
    </fieldset>
    <fieldset>
      <legend>Its tags</legend>
      <div class="try-checks" id="t-ticked"></div>
    </fieldset>
    <fieldset>
      <legend>Add tags</legend>
      <input type="search" id="t-tagq" class="tagq" placeholder="Find one of the 200 tags" aria-label="Find a tag">
      <div class="try-checks" id="t-tags"></div>
      <button type="button" id="t-more" class="more">Show all 200 tags</button>
    </fieldset>
  </form>
</div>

</div>

<script src="{{ '/assets/try.js' | relative_url }}?v=4"></script>

## How to read it

- **The number** is the prediction. The shaded band is ± 9.87 pp, the model's test MAE: 61 % of the test
  games fall within 10 pp. The red marker is the true share of the game you picked.
- **The bars** split the difference between the prediction and the training mean. Together with the last
  bar they add up to the prediction exactly.
- **Predictions stay close to the mean**, so a badly received game is usually predicted too high.

**Why some famous games need your help.** 1,049 products, among them Hades, Stardew Valley, Terraria and
Elden Ring, have no tags and no price in the dataset. The page finds them, but you have to tick the tags
they have on Steam. Games released after October 2023 are not in the data; describe them yourself.

## How it works

`python code/export_web_model.py` fits the chosen pipeline on the same 13,632 training rows as the
[model page](model.md) and writes its intercept and coefficients to `assets/model.json`, together with the
product list. The page adds up *coefficient × feature*, nothing is sent to a server. The script also
recomputes all 3,409 test predictions from the exported numbers: the largest difference from scikit-learn
is 9.4e-06 pp.

**Similar games** are a separate demonstration, not part of the evaluated model: games with at least 500
reviews are ranked by the cosine similarity of their tags, where rare tags and tags with more votes count
more.

The same prediction from the command line:

```
python code/predict.py --game "The Witcher 2"
python code/predict.py --price 29.99 --year 2022 --reviews 5000 --n-tags 20 --platforms win,steam_deck --tags "Survival,Open World,Crafting,Co-op,Multiplayer,Action"
```
