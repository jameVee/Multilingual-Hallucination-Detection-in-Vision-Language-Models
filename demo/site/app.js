"use strict";
(() => {
  const LABELS = ["invention", "mischaracterization", "OCR", "miscounting", "other"];
  const NAMES = { invention: "Invention", mischaracterization: "Mischaracterization", OCR: "OCR", miscounting: "Miscounting", other: "Other" };
  const DEFS = {
    invention: "Entities, objects, properties or events that are not in the image.",
    mischaracterization: "A wrong description of something that is visible.",
    OCR: "Misreading text that appears in the image.",
    miscounting: "Wrong number of visible items.",
    other: "A hallucination that fits none of the other classes.",
  };
  const LANG_NAMES = { en: "English", fr: "French", it: "Italian", zh: "Chinese" };

  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const cvar = (label) => `var(--c-${label})`;
  const pct = (p) => `${Math.round(p * 100)}%`;

  const state = { all: [], view: [], idx: 0, lang: "all", cat: "all", source: "pred" };

  // ---------- category definitions ----------
  const defs = $("cat-defs");
  for (const l of LABELS) {
    const d = el("div");
    d.style.setProperty("--c", cvar(l));
    d.append(el("dt", null, NAMES[l]), el("dd", null, DEFS[l]));
    defs.append(d);
  }

  // ---------- per-character label probabilities ----------
  // Offsets come from Python, i.e. Unicode code points: index Array.from(text), not UTF-16 units.
  function charProbs(spans, n) {
    const probs = {};
    for (const s of spans) {
      if (!LABELS.includes(s.label)) continue;
      const arr = probs[s.label] || (probs[s.label] = new Float32Array(n));
      const a = Math.max(0, s.start), b = Math.min(n, s.end);
      for (let i = a; i < b; i++) if (s.prob > arr[i]) arr[i] = s.prob;
    }
    return probs;
  }

  // Minimal markdown (bold markers and heading hashes) without moving any offset:
  // the marker characters stay in the DOM but are hidden.
  function markdownFlags(chars) {
    const n = chars.length, hide = new Uint8Array(n), bold = new Uint8Array(n);
    let open = -1;
    for (let i = 0; i < n - 1; i++) {
      if (chars[i] === "\n" && chars[i + 1] === "\n") open = -1;   // never pair across paragraphs
      if (chars[i] === "*" && chars[i + 1] === "*") {
        if (open < 0) open = i;
        else { hide[open] = hide[open + 1] = hide[i] = hide[i + 1] = 1; bold.fill(1, open + 2, i); open = -1; }
        i++;
      }
    }
    for (let i = 0; i < n; i++) {
      if ((i === 0 || chars[i - 1] === "\n") && chars[i] === "#") {
        let j = i;
        while (j < n && chars[j] === "#") j++;
        if (chars[j] !== " ") continue;
        hide.fill(1, i, j + 1);
        let k = j + 1;
        while (k < n && chars[k] !== "\n") k++;
        bold.fill(1, j + 1, k);
        i = k;
      }
    }
    return { hide, bold };
  }

  function renderAnswer(rec, source) {
    const chars = Array.from(rec.answer);
    const n = chars.length;
    const probs = charProbs(rec[source], n);
    const md = markdownFlags(chars);
    const present = Object.keys(probs);
    const sig = (i) => {
      let s = md.hide[i] ? "h" : md.bold[i] ? "b" : "";
      for (const l of present) if (probs[l][i] > 0) s += `|${l}:${probs[l][i].toFixed(2)}`;
      return s;
    };
    const box = $("answer");
    box.replaceChildren();
    box.lang = rec.lang;
    let i = 0;
    while (i < n) {
      const key = sig(i);
      let j = i + 1;
      while (j < n && sig(j) === key) j++;
      const text = chars.slice(i, j).join("");
      const hits = present.filter((l) => probs[l][i] > 0)
        .map((l) => ({ label: l, p: probs[l][i] })).sort((a, b) => b.p - a.p);
      let node;
      if (md.hide[i]) {
        node = el("span", "md-hide", text);
      } else if (hits.length) {
        node = el("span", "seg", text);
        node.tabIndex = 0;
        node.style.setProperty("--c", cvar(hits[0].label));
        node.style.setProperty("--a", (0.12 + 0.6 * hits[0].p).toFixed(3));
        if (hits.length > 1) { node.classList.add("multi"); node.style.setProperty("--c2", cvar(hits[1].label)); }
        node.dataset.hits = JSON.stringify(hits);
      } else {
        node = document.createTextNode(text);
      }
      if (md.bold[i] && node.nodeType === 1) node.classList.add("md-b");
      else if (md.bold[i]) { const b = el("span", "md-b"); b.append(node); node = b; }
      box.append(node);
      i = j;
    }
    renderSpanList(chars, probs, source);
    renderLegend(present);
  }

  // Contiguous runs per label, so a phrase that J1 splits into graded pieces is listed once.
  function renderSpanList(chars, probs, source) {
    const runs = [];
    for (const l of Object.keys(probs)) {
      const arr = probs[l];
      let i = 0;
      while (i < arr.length) {
        if (arr[i] <= 0) { i++; continue; }
        let j = i, peak = 0;
        while (j < arr.length && arr[j] > 0) { peak = Math.max(peak, arr[j]); j++; }
        runs.push({ start: i, end: j, label: l, peak, text: chars.slice(i, j).join("").replace(/\*\*/g, "").trim() });
        i = j;
      }
    }
    runs.sort((a, b) => a.start - b.start || b.peak - a.peak);
    const ul = $("span-list");
    ul.replaceChildren();
    $("span-count").textContent = `(${runs.length})`;
    if (!runs.length) {
      ul.append(el("li", "none", source === "pred"
        ? "No hallucination detected. The detector considers the whole answer grounded in the image."
        : "The annotators marked no hallucination in this answer."));
      return;
    }
    for (const r of runs) {
      const li = el("li");
      li.style.setProperty("--c", cvar(r.label));
      const bar = el("span", "bar");
      const fill = el("b"); fill.style.width = pct(r.peak);
      bar.append(fill);
      li.append(el("span", "txt", `“${r.text}”`), el("span", "lab", NAMES[r.label]), bar, el("span", "pv", pct(r.peak)));
      li.title = r.text;
      ul.append(li);
    }
  }

  function renderLegend(present) {
    const lg = $("legend");
    lg.replaceChildren();
    for (const l of LABELS) {
      const s = el("span");
      s.style.setProperty("--c", cvar(l));
      s.style.opacity = present.includes(l) ? "1" : ".45";
      s.append(el("i"), document.createTextNode(NAMES[l]));
      lg.append(s);
    }
    const r = el("span", "ramp");
    r.append(document.createTextNode("low"), el("b"), document.createTextNode("high"));
    lg.append(r);
  }

  // ---------- tooltip ----------
  const tip = $("tip");
  let tipFor = null;
  function showTip(target, x, y) {
    const hits = JSON.parse(target.dataset.hits);
    tip.replaceChildren();
    for (const h of hits) {
      const row = el("div", "row");
      const name = el("span");
      const sw = el("i"); sw.style.setProperty("--c", cvar(h.label));
      name.append(sw, document.createTextNode(NAMES[h.label]));
      row.append(name, el("b", null, pct(h.p)));
      tip.append(row);
    }
    tip.append(el("div", "hint", state.source === "pred"
      ? "J1 probability for these characters"
      : "share of annotators who marked these characters"));
    tip.hidden = false;
    if (tipFor && tipFor !== target) tipFor.classList.remove("active");
    tipFor = target;
    target.classList.add("active");
    const rect = target.getClientRects()[0] || target.getBoundingClientRect();
    const px = x ?? rect.left + rect.width / 2;
    const top = y != null ? y : rect.top;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    let left = Math.min(Math.max(8, px - w / 2), window.innerWidth - w - 8);
    let t = top - h - 12;
    if (t < 8) t = (y != null ? y : rect.bottom) + 16;
    tip.style.left = `${left}px`;
    tip.style.top = `${t}px`;
  }
  function hideTip() {
    tip.hidden = true;
    if (tipFor) tipFor.classList.remove("active");
    tipFor = null;
  }
  const answerBox = $("answer");
  answerBox.addEventListener("pointermove", (e) => {
    const t = e.target.closest(".seg");
    if (t && e.pointerType === "mouse") showTip(t, e.clientX, e.clientY);
    else if (!t && e.pointerType === "mouse") hideTip();
  });
  answerBox.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse") hideTip(); });
  answerBox.addEventListener("click", (e) => {
    const t = e.target.closest(".seg");
    if (t) { e.stopPropagation(); if (tipFor === t && e.pointerType !== "mouse") hideTip(); else showTip(t); }
  });
  answerBox.addEventListener("focusin", (e) => { if (e.target.classList.contains("seg")) showTip(e.target); });
  answerBox.addEventListener("focusout", hideTip);
  document.addEventListener("click", hideTip);
  window.addEventListener("scroll", hideTip, { passive: true });

  // ---------- gallery ----------
  function labelsOf(rec) {
    return new Set([...rec.pred, ...rec.gold].map((s) => s.label));
  }
  function applyFilters(keepId) {
    state.view = state.all.filter((r) =>
      (state.lang === "all" || r.lang === state.lang) &&
      (state.cat === "all" || labelsOf(r).has(state.cat)));
    const k = state.view.findIndex((r) => r.id === keepId);
    state.idx = k >= 0 ? k : 0;
    renderStrip();
    render();
  }

  function renderStrip() {
    const strip = $("strip");
    strip.replaceChildren();
    if (!state.view.length) { strip.append(el("p", "empty", "No example matches these filters.")); return; }
    state.view.forEach((r, i) => {
      const b = el("button");
      b.type = "button";
      b.setAttribute("aria-label", `${LANG_NAMES[r.lang]} example ${i + 1}: ${r.question}`);
      const img = el("img"); img.src = r.image; img.alt = ""; img.loading = "lazy"; img.decoding = "async";
      b.append(img, el("span", "lang", r.lang));
      b.addEventListener("click", () => { state.idx = i; render(); });
      strip.append(b);
    });
  }

  function render() {
    const card = $("card");
    if (!state.view.length) { card.hidden = true; return; }
    card.hidden = false;
    const rec = state.view[state.idx];
    const img = $("img");
    img.src = rec.image;
    img.alt = `Image the question is about: ${rec.question}`;
    $("question").textContent = rec.question;

    const meta = $("meta");
    meta.replaceChildren(el("span", "badge", LANG_NAMES[rec.lang]), el("span", "badge badge-id", rec.id));
    if (!rec.gold.length && !rec.pred.length) meta.append(el("span", "badge", "no hallucination"));
    else meta.append(el("span", "badge", `agreement with annotators (char IoU): ${rec.agreement.toFixed(2)}`));

    $("source-note").textContent = state.source === "pred"
      ? "highlights: J1 output · shade = probability"
      : "highlights: human annotators · shade = share of annotators";
    renderAnswer(rec, state.source);

    $("pos").textContent = `${state.idx + 1} / ${state.view.length}`;
    $("prev").disabled = state.idx === 0;
    $("next").disabled = state.idx === state.view.length - 1;
    const buttons = $("strip").querySelectorAll("button");
    buttons.forEach((b, i) => b.setAttribute("aria-current", i === state.idx ? "true" : "false"));
    const cur = buttons[state.idx];
    if (cur) {
      const strip = $("strip");
      const left = cur.offsetLeft - strip.offsetLeft - strip.clientWidth / 2 + cur.clientWidth / 2;
      strip.scrollTo({ left, behavior: "smooth" });
    }
    const nxt = state.view[state.idx + 1];
    if (nxt) { const pre = new Image(); pre.src = nxt.image; }
    try { history.replaceState(null, "", `#ex=${encodeURIComponent(rec.id)}`); } catch (_) { /* file:// or sandbox */ }
    hideTip();
  }

  function go(d) {
    const k = state.idx + d;
    if (k >= 0 && k < state.view.length) { state.idx = k; render(); }
  }

  function buildControls() {
    const lf = $("lang-filter");
    for (const [code, name] of [["all", "All"], ["en", "EN"], ["fr", "FR"], ["it", "IT"], ["zh", "ZH"]]) {
      const b = el("button", null, name);
      b.type = "button";
      b.dataset.lang = code;
      b.setAttribute("aria-pressed", String(code === "all"));
      if (code !== "all") b.setAttribute("aria-label", LANG_NAMES[code]);
      b.addEventListener("click", () => {
        state.lang = code;
        lf.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
        applyFilters(state.view[state.idx] && state.view[state.idx].id);
      });
      lf.append(b);
    }
    const cf = $("cat-filter");
    cf.append(new Option("All categories", "all"));
    for (const l of LABELS) cf.append(new Option(NAMES[l], l));
    cf.addEventListener("change", () => { state.cat = cf.value; applyFilters(state.view[state.idx] && state.view[state.idx].id); });

    const st = $("source-toggle");
    st.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
      state.source = b.dataset.source;
      st.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      render();
    }));
    $("prev").addEventListener("click", () => go(-1));
    $("next").addEventListener("click", () => go(1));
    document.addEventListener("keydown", (e) => {
      if (e.target.closest && e.target.closest("input, select, textarea")) return;
      const demo = $("demo").getBoundingClientRect();
      if (demo.bottom < 0 || demo.top > window.innerHeight) return;
      if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "ArrowRight") go(1);
    });
  }

  buildControls();
  fetch("data/samples.json")
    .then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then((data) => {
      state.all = data;
      const m = /#ex=([^&]+)/.exec(location.hash);
      applyFilters(m ? decodeURIComponent(m[1]) : null);
      if (m) $("demo").scrollIntoView();
    })
    .catch(() => {
      $("card").replaceChildren(el("p", "empty", "Could not load the examples. If you opened index.html from disk, serve the folder over HTTP instead (python -m http.server)."));
    });
})();
