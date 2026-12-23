// "Try the model" page: the chosen linear regression, computed in the browser.
// assets/model.json is written by code/export_web_model.py:
//   prediction [%] = intercept + sum(coefficient * feature)
// Features, in order: price, year, log10(reviews), tags in total, 4 platforms, 200 tags, price missing.
(function () {
  "use strict";
  const app = document.getElementById("tryapp");
  if (!app) return;
  const $ = (id) => document.getElementById(id);
  const PLATS = [["win", "Windows"], ["mac", "macOS"], ["linux", "Linux"], ["steam_deck", "Steam Deck"]];
  const STATUS = ["training game", "test game", "no tags in the data", "under 100 reviews", "tool or device"];
  const [TITLE, Y, ST, PRICE, YEAR, REVIEWS, NTAGS, PLAT, TAGS] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
  const T0 = 8;                  // position of the first tag coefficient
  const SHOWN = 40;              // tags shown before "show all" (count)
  const SIMILAR = 10;            // similar games listed (count)
  const SIMILAR_MIN = 500;       // a similar game needs at least this many reviews (count)
  let M, G, F2P, norms, names, idf, order;
  let ticked = [];               // tag numbers, strongest first
  let current = null;            // the product picked in the search box
  let edited = false, hits = [], active = -1, allTags = false;

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const signed = (v) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(1);
  const norm = (s) => s.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f™®©:'’\-–.,!?]/g, "").replace(/\s+/g, " ").trim();

  // ---------------- model ----------------
  function readForm() {
    const notes = [];
    const year = parseInt($("t-year").value, 10), reviews = parseInt($("t-reviews").value, 10);
    if (isNaN(year)) return { error: "Enter a release year." };
    if (isNaN(reviews) || reviews < 1) return { error: "Enter the number of user reviews (at least 1)." };
    if (!ticked.length) return { error: "Tick at least one tag: tags carry most of the information." };
    let price = parseFloat($("t-price").value);
    const missing = isNaN(price) || (price <= 0 && !ticked.includes(F2P));
    if (missing) {
      price = M.price_median;
      notes.push("No price (or 0 $ without the Free to Play tag): treated as missing, as in training.");
    }
    let nTags = parseInt($("t-ntags").value, 10);
    nTags = Math.min(Math.max(isNaN(nTags) ? 0 : nTags, ticked.length, 1), 20);
    if (reviews < 100) notes.push("The model was trained on games with at least 100 reviews; this is extrapolation.");
    if (reviews > M.max_reviews) notes.push("More reviews than any training game (" + M.max_reviews.toLocaleString("en-US") + "); this is extrapolation.");
    if (year < 1997 || year > 2023) notes.push("The training games were released 1997–2023; this is extrapolation.");
    return { x: [price, year, Math.log10(reviews), nTags].concat(PLATS.map(([k]) => +$("p-" + k).checked)), missing, notes };
  }

  // Contributions relative to the average training game; they sum to prediction − training mean.
  function explain(f) {
    const c = M.coef, m = M.mean, last = c.length - 1;
    const d = f.x.map((v, j) => c[j] * (v - m[j]));
    const parts = [["Number of reviews", d[2]], ["Release year", d[1]], ["Tags in total", d[3]],
      ["Price", d[0] + c[last] * (f.missing - m[last])], ["Platforms", d[4] + d[5] + d[6] + d[7]]];
    let absent = 0;
    const has = new Set(ticked);
    M.tags.forEach((t, i) => {
      if (has.has(i)) parts.push(["Tag: " + t, c[T0 + i] * (1 - m[T0 + i])]);
      else absent -= c[T0 + i] * m[T0 + i];
    });
    parts.push(["Tags it does not have", absent]);
    return parts.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  }

  // ---------------- similar games ----------------
  const weight = (r, i) => idf[i] / (1 + r / 5);        // earlier (more voted) and rarer tags count more
  function prepareSimilar() {
    const n = new Float64Array(M.tags.length);
    order = [];
    G.forEach((g, k) => { if (g[ST] < 2 && g[REVIEWS] >= SIMILAR_MIN && g[TAGS].length) { order.push(k); g[TAGS].forEach((i) => n[i]++); } });
    idf = n.map((v) => Math.log(order.length / Math.max(v, 1)));
    norms = order.map((k) => Math.sqrt(G[k][TAGS].reduce((s, i, r) => s + weight(r, i) ** 2, 0)));
  }
  function similar() {
    const w = new Float64Array(M.tags.length);
    let q = 0;
    ticked.forEach((i, r) => { w[i] = weight(r, i); q += w[i] ** 2; });
    q = Math.sqrt(q);
    if (!q) return [];
    const out = [];
    order.forEach((k, j) => {
      if (current && G[k][TITLE] === current[TITLE]) return;
      let s = 0;
      G[k][TAGS].forEach((i, r) => { if (w[i]) s += w[i] * weight(r, i); });
      if (s) out.push([s / (q * norms[j]), k]);
    });
    return out.sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, SIMILAR);
  }

  // ---------------- output ----------------
  function render() {
    const f = readForm(), has = !f.error;
    app.classList.toggle("is-empty", !has);
    $("t-truemark").hidden = !current;
    if (current) $("t-truemark").style.left = current[Y] + "%";
    let info = "";
    if (current) {
      info = "<b>" + esc(current[TITLE]) + "</b> has " + current[Y] + " % positive reviews.";
      if (current[ST] === 2) info += " Its price and tags are missing in the dataset, so tick the tags it has on Steam" + (ticked.length ? "." : " to get a prediction.");
      else if (current[ST] === 4) info += " It is a tool or a device, so the model did not learn from it.";
      else if (current[ST] === 0) info += " The model learned from this game.";
      else if (current[ST] === 1) info += " The model has never seen this game.";
    }
    if (!has) {
      $("t-pred").textContent = "–";
      $("t-true").innerHTML = info; $("t-true").hidden = !info;
      $("t-notes").textContent = f.error;
      $("t-why").innerHTML = ""; $("t-sim").innerHTML = '<li class="none">Tick at least one tag to see similar games.</li>';
      return;
    }
    const parts = explain(f);
    const raw = M.train_mean + parts.reduce((s, p) => s + p[1], 0);
    const pred = Math.min(Math.max(raw, 0), 100);
    if (raw > 100) f.notes.push("The formula gives " + raw.toFixed(1) + " %; a share cannot exceed 100 %, so it is cut.");
    $("t-pred").textContent = pred.toFixed(1) + " %";
    $("t-mark").style.left = pred + "%";
    const lo = Math.max(pred - M.test_mae, 0), hi = Math.min(pred + M.test_mae, 100);
    $("t-band").style.left = lo + "%"; $("t-band").style.width = (hi - lo) + "%";
    if (current) info += (edited ? " Prediction with your changes: " : " Error (true − predicted): ") +
      (edited ? pred.toFixed(1) + " %." : signed(current[Y] - pred) + " pp.");
    $("t-true").innerHTML = info; $("t-true").hidden = !info;
    $("t-notes").textContent = f.notes.join(" ");

    const top = parts.slice(0, 8), rest = parts.slice(8);
    if (rest.length) top.push([rest.length + " smaller ones", rest.reduce((s, p) => s + p[1], 0)]);
    const scale = Math.max(...top.map((p) => Math.abs(p[1])), 5);
    $("t-why").innerHTML = top.map(([n, v]) =>
      '<li><span class="n">' + esc(n) + '</span><span class="b"><i class="' + (v < 0 ? "neg" : "pos") + '" style="width:' +
      (Math.abs(v) / scale * 50).toFixed(1) + '%"></i></span><span class="v">' + signed(v) + "</span></li>").join("");

    $("t-sim").innerHTML = similar().map(([s, k]) => {
      const g = G[k];
      return '<li><button type="button" data-k="' + k + '"><span class="n">' + esc(g[TITLE]) + " <small>" + g[YEAR] +
        "</small></span><span class=\"v\">" + g[Y] + " %</span></button></li>";
    }).join("");
  }

  // ---------------- tags ----------------
  function drawTags() {
    const q = norm($("t-tagq").value);
    const has = new Set(ticked);
    let list = M.tags.map((_, i) => i).filter((i) => !has.has(i) && (!q || names[i].includes(q)));
    const more = list.length;
    if (!q && !allTags) list = list.slice(0, SHOWN);
    const chip = (i) => '<label><input type="checkbox" value="' + i + '"' + (has.has(i) ? " checked" : "") + ">" + esc(M.tags[i]) + "</label>";
    $("t-ticked").innerHTML = ticked.map(chip).join("") || '<span class="note">None yet.</span>';
    $("t-tags").innerHTML = list.map(chip).join("") || '<span class="note">No such tag among the 200 the model knows. Leave it out; it still counts in Tags in total.</span>';
    $("t-more").hidden = !!q || allTags || more <= SHOWN;
  }
  function toggleTag(i, on) {
    ticked = ticked.filter((t) => t !== i);
    if (on) {
      if (ticked.length >= 20) { drawTags(); $("t-notes").textContent = "Steam shows at most 20 tags per game."; return; }
      ticked.push(i);
    }
    edited = true;
    if (+$("t-ntags").value < ticked.length) $("t-ntags").value = ticked.length;
    drawTags(); render();
  }

  // ---------------- search ----------------
  function search(q) {
    const nq = norm(q), exact = [], starts = [], contains = [];
    if (nq.length < 2) return [];
    for (let i = 0; i < G.length && starts.length < 12; i++) {      // most reviewed first
      const t = G[i].n;
      if (t === nq) exact.push(i);
      else if (t.startsWith(nq)) starts.push(i);
      else if (contains.length < 12 && t.includes(nq)) contains.push(i);
    }
    return exact.concat(starts, contains).slice(0, 12);
  }
  function showHits() {
    const box = $("t-hits"), inp = $("t-game");
    box.hidden = !hits.length;
    inp.setAttribute("aria-expanded", String(!!hits.length));
    if (hits.length) inp.setAttribute("aria-activedescendant", "hit-" + active); else inp.removeAttribute("aria-activedescendant");
    box.innerHTML = hits.map((i, n) => {
      const g = G[i];
      return '<li role="option" id="hit-' + n + '" aria-selected="' + (n === active) + '" data-i="' + i + '"><span>' + esc(g[TITLE]) +
        " <small>" + g[YEAR] + '</small></span><em class="st' + g[ST] + '">' + STATUS[g[ST]] + "</em></li>";
    }).join("");
    const on = box.querySelector('[aria-selected="true"]');
    if (on) on.scrollIntoView({ block: "nearest" });
  }
  function fill(price, year, reviews, nTags, plat, tags) {
    $("t-price").value = price; $("t-year").value = year; $("t-reviews").value = reviews; $("t-ntags").value = nTags;
    PLATS.forEach(([k], b) => { $("p-" + k).checked = !!((plat >> b) & 1); });
    ticked = tags.slice(); edited = false;
    $("t-tagq").value = "";
    drawTags();
  }
  function pick(i) {
    const g = current = G[i], blank = g[ST] === 2;
    $("t-game").value = g[TITLE];
    hits = []; showHits();
    // games without tags are mostly popular ones; popular games carry the full 20 tags
    fill(g[PRICE] || (g[TAGS].includes(F2P) ? 0 : ""), g[YEAR], g[REVIEWS], blank ? 20 : g[NTAGS], g[PLAT], g[TAGS]);
    render();
  }
  function reset() {
    current = null; hits = []; showHits(); $("t-game").value = "";
    fill(29.99, 2022, 5000, 20, 9, ["Survival", "Open World", "Crafting", "Co-op", "Multiplayer", "Action"].map((t) => M.tags.indexOf(t)).filter((i) => i >= 0));
    render();
  }

  function setup() {
    G = M.games; F2P = M.tags.indexOf("Free to Play"); names = M.tags.map(norm);
    G.forEach((g) => { g.n = norm(g[TITLE]); });
    prepareSimilar();
    $("t-plats").innerHTML = PLATS.map(([k, name]) => '<label><input type="checkbox" id="p-' + k + '">' + name + "</label>").join("");
    $("t-count").textContent = G.length.toLocaleString("en-US");
    const inp = $("t-game");
    inp.disabled = false;
    ["t-price", "t-year", "t-reviews", "t-ntags"].forEach((id) => $(id).addEventListener("input", () => { edited = true; render(); }));
    $("t-plats").addEventListener("change", () => { edited = true; render(); });
    $("t-form").addEventListener("submit", (e) => e.preventDefault());
    ["t-ticked", "t-tags"].forEach((id) => $(id).addEventListener("change", (e) => toggleTag(+e.target.value, e.target.checked)));
    $("t-tagq").addEventListener("input", drawTags);
    $("t-more").addEventListener("click", () => { allTags = true; drawTags(); });
    inp.addEventListener("input", () => { hits = search(inp.value); active = 0; showHits(); });
    inp.addEventListener("keydown", (e) => {
      if (!hits.length) return;
      if (e.key === "ArrowDown") active = (active + 1) % hits.length;
      else if (e.key === "ArrowUp") active = (active - 1 + hits.length) % hits.length;
      else if (e.key === "Enter") { e.preventDefault(); return pick(hits[active]); }
      else if (e.key === "Escape") hits = [];
      else return;
      e.preventDefault(); showHits();
    });
    $("t-hits").addEventListener("mousedown", (e) => {
      const li = e.target.closest("li[data-i]");
      if (li) { e.preventDefault(); pick(+li.dataset.i); }
    });
    inp.addEventListener("blur", () => { hits = []; showHits(); });
    $("t-sim").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-k]");
      if (b) { pick(+b.dataset.k); $("t-start").scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" }); }
    });
    $("t-reset").addEventListener("click", reset);
    reset();
  }

  fetch(app.dataset.model).then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then((m) => { M = m; setup(); })
    .catch(() => { $("t-pred").textContent = "–"; $("t-notes").textContent = "The model file could not be loaded. Reload the page to try again."; });
})();
