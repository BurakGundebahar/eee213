// "Try the model" page: k-NN (k = 20) prediction in the browser.
// Uses assets/model.json written by code/export_web_model.py; rebuilds the same 29 features
// (28 imputed features + missing-price indicator), scales them with the exported StandardScaler
// mean and scale, and averages the targets of the 20 nearest training rows.
(function () {
  "use strict";
  const app = document.getElementById("tryapp");
  if (!app) return;
  const $ = (id) => document.getElementById(id);
  const PLATS = [["win", "Windows"], ["mac", "macOS"], ["linux", "Linux"], ["steam_deck", "Steam Deck"]];
  const TEST_MAE = 10.4;
  let M = null, A = null, nF = 0, testIndex = new Map(), current = null;

  function featureRow(price, year, reviews, nTags, platBits, tagBits) {
    const f = [price === null ? M.price_median : price, year, Math.log10(reviews), nTags];
    for (let b = 0; b < 4; b++) f.push((platBits >> b) & 1);
    for (let i = 0; i < M.tags.length; i++) f.push((tagBits >> i) & 1);
    f.push(price === null ? 1 : 0);
    return f;
  }
  function scaled(f) { return f.map((v, j) => (v - M.mean[j]) / M.scale[j]); }

  function buildTrainMatrix() {
    const rows = M.train.x;
    nF = M.mean.length;
    A = new Float64Array(rows.length * nF);
    rows.forEach((r, i) => {
      const s = scaled(featureRow(...r));
      for (let j = 0; j < nF; j++) A[i * nF + j] = s[j];
    });
  }

  function knn(q) {
    const n = M.train.y.length, d = new Float64Array(n), idx = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0, o = i * nF;
      for (let j = 0; j < nF; j++) { const t = A[o + j] - q[j]; s += t * t; }
      d[i] = s; idx[i] = i;
    }
    const order = Array.from(idx).sort((a, b) => d[a] - d[b] || a - b).slice(0, M.k);
    const pred = order.reduce((s, i) => s + M.train.y[i], 0) / M.k;
    return { pred, order, dist: order.map((i) => Math.sqrt(Math.max(d[i], 0))) };
  }

  function readForm() {
    const price = parseFloat($("t-price").value);
    const year = parseInt($("t-year").value, 10);
    const reviews = parseInt($("t-reviews").value, 10);
    let nTags = parseInt($("t-ntags").value, 10);
    let platBits = 0, tagBits = 0, nChosen = 0;
    PLATS.forEach(([k], b) => { if ($("p-" + k).checked) platBits |= 1 << b; });
    M.tags.forEach((t, i) => { if ($("g-" + i).checked) { tagBits |= 1 << i; nChosen++; } });
    const notes = [];
    const f2p = (tagBits >> M.tags.indexOf("Free to Play")) & 1;
    let p = isNaN(price) ? null : Math.max(price, 0);
    if (p === 0 && !f2p) { p = null; notes.push("Price 0 $ without the Free to Play tag counts as missing (as in training); the training median " + M.price_median.toFixed(2) + " $ is used."); }
    if (p === null && isNaN(price)) notes.push("No price given: the training median is used.");
    if (isNaN(year)) return { error: "Enter a release year." };
    if (isNaN(reviews) || reviews < 100) return { error: "Enter at least 100 user reviews: the model was trained only on games with 100 or more." };
    if (isNaN(nTags)) nTags = Math.max(nChosen, 1);
    if (nTags < nChosen) { nTags = nChosen; notes.push("Store tags in total raised to " + nChosen + ", the number of ticked tags."); }
    nTags = Math.min(Math.max(nTags, 1), 20);
    if (year < 1997 || year > 2023) notes.push("The training games were released 1997–2023; other years are extrapolation.");
    if (reviews > 207000) notes.push("More reviews than any training game (207,000); extrapolation.");
    return { row: [p, year, reviews, nTags, platBits, tagBits], notes };
  }

  function render() {
    if (!M) return;
    const r = readForm();
    const nn = $("t-nn");
    if (r.error) {
      $("t-pred").textContent = "–"; $("t-notes").textContent = r.error;
      nn.innerHTML = ""; return;
    }
    const res = knn(scaled(featureRow(...r.row)));
    $("t-pred").textContent = res.pred.toFixed(1) + " %";
    $("t-mark").style.left = res.pred + "%";
    const lo = Math.max(res.pred - TEST_MAE, 0), hi = Math.min(res.pred + TEST_MAE, 100);
    $("t-band").style.left = lo + "%"; $("t-band").style.width = (hi - lo) + "%";
    $("t-notes").textContent = r.notes.join(" ");

    const same = current && sameRow(current.row, r.row);
    if (same) {
      const err = current.y - res.pred;
      $("t-true").hidden = false; $("t-truemark").hidden = false;
      $("t-truemark").style.left = current.y + "%";
      $("t-true").innerHTML = "<b>" + esc(current.title) + "</b>: true share " + current.y +
        " %, error " + (err >= 0 ? "+" : "−") + Math.abs(err).toFixed(1) + " pp (true − predicted).";
    } else {
      $("t-true").hidden = true; $("t-truemark").hidden = true;
    }

    nn.innerHTML = res.order.map((i, n) =>
      "<tr><td>" + (n + 1) + "</td><td>" + esc(M.train.title[i]) + "</td><td>" + M.train.y[i] +
      "</td><td>" + res.dist[n].toFixed(2) + "</td></tr>").join("");
  }

  function sameRow(a, b) { return a.every((v, i) => v === b[i]); }
  function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }

  function fill(row) {
    const [p, year, reviews, nTags, platBits, tagBits] = row;
    $("t-price").value = p === null ? 0 : p;
    $("t-year").value = year; $("t-reviews").value = reviews; $("t-ntags").value = nTags;
    PLATS.forEach(([k], b) => { $("p-" + k).checked = !!((platBits >> b) & 1); });
    M.tags.forEach((t, i) => { $("g-" + i).checked = !!((tagBits >> i) & 1); });
  }

  function pickGame() {
    const i = testIndex.get($("t-game").value);
    if (i === undefined) return;
    const row = M.test.x[i].slice();
    fill(row);
    // a missing price is shown as 0 $; readForm turns 0 $ without Free to Play back into missing
    current = { row: readForm().row, y: M.test.y[i], title: M.test.title[i] };
    render();
  }

  function setup() {
    $("t-plats").innerHTML = PLATS.map(([k, name]) =>
      '<label><input type="checkbox" id="p-' + k + '"' + (k === "win" ? " checked" : "") + "> " + name + "</label>").join("");
    $("t-tags").innerHTML = M.tags.map((t, i) =>
      '<label><input type="checkbox" id="g-' + i + '"> ' + esc(t) + "</label>").join("");
    const seen = new Map();
    M.test.title.forEach((t, i) => { const key = seen.has(t) ? t + " (" + i + ")" : t; seen.set(t, 1); testIndex.set(key, i); });
    $("t-games").innerHTML = Array.from(testIndex.keys()).sort((a, b) => a.localeCompare(b))
      .map((t) => '<option value="' + esc(t) + '">').join("");
    $("t-form").addEventListener("input", render);
    $("t-form").addEventListener("change", render);
    $("t-game").addEventListener("change", pickGame);
    $("t-game").addEventListener("input", () => { if (testIndex.has($("t-game").value)) pickGame(); });
    $("t-reset").addEventListener("click", () => {
      $("t-game").value = ""; current = null;
      fill([9.99, 2023, 500, 16, 1, 0]);   // defaults: 9.99 $, 2023, 500 reviews, 16 tags, Windows only, no tags
      render();
    });
    render();
  }

  fetch(app.dataset.model).then((r) => r.json()).then((m) => {
    M = m; buildTrainMatrix(); setup();
  }).catch(() => { $("t-nn").innerHTML = '<tr><td colspan="4">Could not load the model file.</td></tr>'; });
})();
