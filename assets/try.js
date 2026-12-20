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
  const STATUS = ["training game", "test game", "left out: no tags in the data", "left out: fewer than 100 reviews"];
  const TEST_MAE = 10.4;
  const DEFAULTS = [9.99, 2023, 500, 16, 1, 0];   // 9.99 $, 2023, 500 reviews, 16 tags, Windows only, no tags
  let M = null, A = null, nF = 0, G = [], current = null, hits = [], active = -1;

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

  // skip: index of a training row to leave out (a training game is not its own neighbour)
  function knn(q, skip) {
    const n = M.train.y.length, d = new Float64Array(n), idx = [];
    for (let i = 0; i < n; i++) {
      if (i === skip) continue;
      let s = 0;
      const o = i * nF;
      for (let j = 0; j < nF; j++) { const t = A[o + j] - q[j]; s += t * t; }
      d[i] = s; idx.push(i);
    }
    const order = idx.sort((a, b) => d[a] - d[b] || a - b).slice(0, M.k);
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
    if (isNaN(price)) notes.push("No price given: the training median (" + M.price_median.toFixed(2) + " $) is used.");
    if (isNaN(year)) return { error: "Enter a release year." };
    if (isNaN(reviews) || reviews < 1) return { error: "Enter the number of user reviews (at least 1)." };
    if (reviews < 100) notes.push("Fewer than 100 reviews: the model was trained only on games with 100 or more, so this is extrapolation.");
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
    const same = current && sameRow(current.row, r.row);
    if (current && current.noTags && same) {
      $("t-pred").textContent = "–";
      $("t-band").style.width = "0"; $("t-mark").style.left = "-10%";
      $("t-true").hidden = false; $("t-truemark").hidden = false;
      $("t-truemark").style.left = current.y + "%";
      $("t-true").innerHTML = "<b>" + esc(current.title) + "</b>: true share " + current.y + " %. " +
        "Its price and store tags are <b>missing in the dataset</b>, so it was left out of the model. " +
        "Tick the tags it has on Steam (and enter its price) to get a prediction.";
      $("t-notes").textContent = "";
      nn.innerHTML = '<tr><td colspan="4">Tick at least one tag to see the nearest training games.</td></tr>';
      return;
    }
    const skip = same && current.status === 0 ? current.trainIdx : -1;
    const res = knn(scaled(featureRow(...r.row)), skip);
    $("t-pred").textContent = res.pred.toFixed(1) + " %";
    $("t-mark").style.left = res.pred + "%";
    const lo = Math.max(res.pred - TEST_MAE, 0), hi = Math.min(res.pred + TEST_MAE, 100);
    $("t-band").style.left = lo + "%"; $("t-band").style.width = (hi - lo) + "%";
    $("t-notes").textContent = r.notes.join(" ");

    if (same) {
      const err = current.y - res.pred;
      let extra = "";
      if (current.status === 0) extra = " It is a training game, so it is left out of its own neighbours.";
      $("t-true").hidden = false; $("t-truemark").hidden = false;
      $("t-truemark").style.left = current.y + "%";
      $("t-true").innerHTML = "<b>" + esc(current.title) + "</b> (" + STATUS[current.status] + "): true share " +
        current.y + " %, error " + (err >= 0 ? "+" : "−") + Math.abs(err).toFixed(1) + " pp (true − predicted)." + extra;
    } else if (current) {
      $("t-true").hidden = false; $("t-truemark").hidden = false;
      $("t-truemark").style.left = current.y + "%";
      $("t-true").innerHTML = "<b>" + esc(current.title) + "</b>" + (current.noTags ? ", with the tags you ticked" : ", edited") +
        ": the real game has " + current.y + " % positive reviews.";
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

  // ---- game search over every game in the data (g: [title, y, status, trainIdx, price, year, reviews, nTags, plat, bits]) ----
  function norm(s) { return s.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f™®©:'’\-–.,!?]/g, "").replace(/\s+/g, " ").trim(); }

  function search(q) {
    const nq = norm(q);
    if (nq.length < 2) return [];
    const starts = [], contains = [];
    for (let i = 0; i < G.length && starts.length < 12; i++) {   // G is sorted by number of reviews
      const t = G[i].n;
      if (t.startsWith(nq)) starts.push(i);
      else if (contains.length < 12 && t.includes(nq)) contains.push(i);
    }
    return starts.concat(contains).slice(0, 12);
  }

  function showHits() {
    const box = $("t-hits");
    if (!hits.length) { box.hidden = true; box.innerHTML = ""; return; }
    box.innerHTML = hits.map((i, n) => {
      const g = G[i].g;
      return '<li role="option" data-i="' + i + '"' + (n === active ? ' class="on"' : "") + "><span>" + esc(g[0]) +
        " <small>(" + g[5] + ")</small></span><em class=\"st st" + g[2] + '">' + STATUS[g[2]].split(":")[0] +
        "</em><small>" + g[6].toLocaleString("en-US") + " reviews</small></li>";
    }).join("");
    box.hidden = false;
  }

  function pick(i) {
    const g = G[i].g;
    $("t-game").value = g[0];
    hits = []; showHits();
    const noTags = g[2] === 2;
    fill([g[4], g[5], g[6], noTags ? 16 : Math.min(Math.max(g[7], 1), 20), g[8], g[9]]);
    if (noTags) $("t-price").value = "";   // price and tags are missing in the source for these games
    current = { row: readForm().row, y: g[1], title: g[0], status: g[2], trainIdx: g[3], noTags };
    render();
  }

  function setup() {
    $("t-plats").innerHTML = PLATS.map(([k, name]) =>
      '<label><input type="checkbox" id="p-' + k + '"' + (k === "win" ? " checked" : "") + "> " + name + "</label>").join("");
    $("t-tags").innerHTML = M.tags.map((t, i) =>
      '<label><input type="checkbox" id="g-' + i + '"> ' + esc(t) + "</label>").join("");
    G = M.games.map((g) => ({ g, n: norm(g[0]) }));
    $("t-count").textContent = G.length.toLocaleString("en-US");

    $("t-form").addEventListener("input", render);
    $("t-form").addEventListener("change", render);
    const inp = $("t-game");
    inp.addEventListener("input", () => { hits = search(inp.value); active = hits.length ? 0 : -1; showHits(); });
    inp.addEventListener("keydown", (e) => {
      if (!hits.length) return;
      if (e.key === "ArrowDown") { active = (active + 1) % hits.length; showHits(); e.preventDefault(); }
      else if (e.key === "ArrowUp") { active = (active - 1 + hits.length) % hits.length; showHits(); e.preventDefault(); }
      else if (e.key === "Enter") { pick(hits[Math.max(active, 0)]); e.preventDefault(); }
      else if (e.key === "Escape") { hits = []; showHits(); }
    });
    $("t-hits").addEventListener("mousedown", (e) => {
      const li = e.target.closest("li[data-i]");
      if (li) { pick(+li.dataset.i); e.preventDefault(); }
    });
    inp.addEventListener("blur", () => setTimeout(() => { hits = []; showHits(); }, 150));
    $("t-reset").addEventListener("click", () => {
      inp.value = ""; current = null; hits = []; showHits();
      fill(DEFAULTS);
      render();
    });
    render();
  }

  fetch(app.dataset.model).then((r) => r.json()).then((m) => {
    M = m; buildTrainMatrix(); setup();
  }).catch(() => { $("t-nn").innerHTML = '<tr><td colspan="4">Could not load the model file.</td></tr>'; });
})();
