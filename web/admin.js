"use strict";
const $ = (selector) => document.querySelector(selector);
const ASPECTS = ["fit", "fabric", "quality", "colour", "delivery"];
const MODELS = [
  { key: "rule_based", name: "Keyword rules", color: "var(--series-1)" },
  { key: "supervised", name: "TF-IDF + Logistic Regression", color: "var(--series-2)" },
  { key: "hybrid", name: "LR + rule fallback", color: "var(--series-3)" }
];
const METRICS = [["accuracy", "Accuracy"], ["macro_precision", "Macro precision"], ["macro_recall", "Macro recall"], ["macro_f1", "Macro F1"]];
const pct = v => (Number(v) * 100).toFixed(1) + "%";

async function api(url, body, timeoutMs = 60000) {
  const controller = new AbortController(), timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { method: body ? "POST" : "GET", headers: body ? { "Content-Type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined, cache: "no-store", signal: controller.signal });
    const data = await response.json().catch(() => { throw new Error("Server returned invalid JSON (HTTP " + response.status + ")."); });
    if (response.status === 401) { window.location.href = "/?admin=1"; throw new Error("Please sign in again."); }
    if (!response.ok) throw new Error(data.error || "HTTP " + response.status);
    return data;
  } catch (error) { if (error.name === "AbortError") throw new Error("Request timed out."); throw error; }
  finally { clearTimeout(timer); }
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}
function message(root, text, className = "empty") { root.replaceChildren(el("p", className, text)); }
function when(iso) { return iso ? new Date(iso).toLocaleString() : "—"; }

function table(headers, rows, numeric = []) {
  const wrap = el("div", "scroll"), tbl = el("table"), head = el("thead"), tr = el("tr");
  headers.forEach((h, i) => { const th = el("th", numeric.includes(i) ? "num" : "", h); th.scope = "col"; tr.append(th); });
  head.append(tr); tbl.append(head);
  const body = el("tbody");
  rows.forEach(row => {
    const r = el("tr");
    row.forEach((cell, i) => {
      const td = el(i === 0 ? "th" : "td", numeric.includes(i) ? "num" : "");
      if (i === 0) td.scope = "row";
      if (cell instanceof Node) td.append(cell); else td.textContent = cell;
      r.append(td);
    });
    body.append(r);
  });
  tbl.append(body); wrap.append(tbl); return wrap;
}

/* ------------------------------------------------------------ charts (SVG, hover tooltips, text alternatives) */
const tip = $("#tooltip");
function attachTip(node, text) {
  node.addEventListener("mousemove", e => { tip.textContent = text; tip.hidden = false; tip.style.left = (e.clientX + 14) + "px"; tip.style.top = (e.clientY + 14) + "px"; });
  node.addEventListener("mouseleave", () => { tip.hidden = true; });
  node.setAttribute("tabindex", "0");
  node.addEventListener("focus", () => { const box = node.getBoundingClientRect(); tip.textContent = text; tip.hidden = false; tip.style.left = box.right + 6 + "px"; tip.style.top = box.top + "px"; });
  node.addEventListener("blur", () => { tip.hidden = true; });
  const title = document.createElementNS("http://www.w3.org/2000/svg", "title"); title.textContent = text; node.append(title);
}
function svg(tag, attrs) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, v));
  return node;
}

/* Grouped vertical bars on a 0–100% scale: categories along x, one bar per series. */
function groupedBars(root, { title, categories, series, format = pct, max = 1 }) {
  const figure = el("figure", "chart-block chart");
  figure.append(el("figcaption", "", title));
  const legend = el("div", "legend");
  series.forEach(s => { const item = el("span"); const swatch = el("i"); swatch.style.background = s.color; item.append(swatch, document.createTextNode(s.name)); legend.append(item); });
  figure.append(legend);
  const W = 760, H = 260, left = 44, bottom = 34, top = 10, plotH = H - top - bottom, plotW = W - left - 10;
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": title + ". " + categories.map((c, ci) => c + ": " + series.map(s => s.name + " " + format(s.values[ci])).join(", ")).join("; ") });
  [0, .25, .5, .75, 1].forEach(f => {
    const y = top + plotH * (1 - f);
    chart.append(svg("line", { x1: left, x2: W - 10, y1: y, y2: y, stroke: "var(--grid)", "stroke-width": 1 }));
    const label = svg("text", { x: left - 6, y: y + 4, "text-anchor": "end" }); label.textContent = Math.round(f * max * 100) + "%"; chart.append(label);
  });
  const groupW = plotW / categories.length, barW = Math.min(34, (groupW - 24) / series.length - 2);
  categories.forEach((category, ci) => {
    const gx = left + groupW * ci + (groupW - (barW + 2) * series.length) / 2;
    series.forEach((s, si) => {
      const value = Math.max(0, Math.min(max, Number(s.values[ci]) || 0)), h = Math.max(1, plotH * value / max);
      const x = gx + si * (barW + 2), y = top + plotH - h;
      const bar = svg("rect", { class: "bar", x, y, width: barW, height: h, rx: 4, fill: s.color });
      chart.append(bar); attachTip(bar, `${s.name} · ${category}: ${format(s.values[ci])}`);
    });
    const label = svg("text", { x: left + groupW * ci + groupW / 2, y: H - 12, "text-anchor": "middle" }); label.textContent = category; chart.append(label);
  });
  figure.append(chart); root.append(figure);
}

/* Horizontal bars for one series (counts or shares). */
function hBars(root, { title, rows, color = "var(--series-1)" }) {
  const figure = el("figure", "chart-block chart");
  figure.append(el("figcaption", "", title));
  const W = 760, rowH = 30, left = 170, H = rows.length * rowH + 8, maxValue = Math.max(1e-9, ...rows.map(r => r.value));
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title + ": " + rows.map(r => r.label + " " + r.display).join(", ") });
  rows.forEach((row, i) => {
    const y = i * rowH + 4, w = Math.max(2, (W - left - 70) * row.value / maxValue);
    const label = svg("text", { x: left - 10, y: y + 15, "text-anchor": "end" }); label.textContent = row.label; chart.append(label);
    const bar = svg("rect", { class: "bar", x: left, y, width: w, height: rowH - 10, rx: 4, fill: color });
    chart.append(bar); attachTip(bar, `${row.label}: ${row.display}${row.extra ? " · " + row.extra : ""}`);
    const value = svg("text", { x: left + w + 8, y: y + 15, class: "value-label" }); value.textContent = row.display; chart.append(value);
  });
  figure.append(chart); root.append(figure);
}

/* Sequential single-hue heatmap: light blue (few) → dark blue (many). */
function heatmap(root, matrix, labels, title) {
  root.append(el("h3", "", title));
  root.append(el("p", "muted", "Rows = actual class · columns = predicted class. The diagonal is correct; darker cells hold more test questions. Hover a cell for details."));
  const maximum = Math.max(1, ...matrix.flat());
  const wrap = el("div", "scroll heatmap"), tbl = el("table"), head = el("tr");
  head.append(el("th", "", "Actual ↓ / Predicted →"));
  labels.forEach(l => head.append(el("th", "", l)));
  tbl.append(head);
  labels.forEach((actual, i) => {
    const row = el("tr"); row.append(el("th", "", actual));
    const total = (matrix[i] || []).reduce((a, b) => a + b, 0);
    labels.forEach((predicted, j) => {
      const value = Number(matrix[i]?.[j] || 0), share = value / maximum;
      const cell = el("td", "", String(value));
      const light = [234, 242, 252], dark = [26, 91, 176];
      const mix = light.map((c, k) => Math.round(c + (dark[k] - c) * share));
      cell.style.background = `rgb(${mix.join(",")})`; cell.style.color = share > .55 ? "#fff" : "#172b26";
      cell.title = `Actual ${actual}, predicted ${predicted}: ${value} of ${total} ${actual} questions` + (i === j ? " (correct)" : "");
      row.append(cell);
    });
    tbl.append(row);
  });
  wrap.append(tbl); root.append(wrap);
}

/* ------------------------------------------------------------ 0. summary */
async function loadSummary() {
  const root = $("#metrics");
  try {
    const s = await api("/api/admin/summary");
    const card = (label, value) => { const c = el("div", "card"); c.append(el("div", "metric", value ?? "—"), el("div", "muted", label)); return c; };
    root.replaceChildren(card("Pending feedback", s.pending), card("Approved", s.approved), card("Rejected", s.rejected),
      card("Approved slang", s.approved_slang), card("Aspect vocabulary", s.vocabulary_size), card("Training examples", s.training_examples));
    return s;
  } catch (error) { message(root, "Summary unavailable: " + error.message, "muted"); return null; }
}

/* ------------------------------------------------------------ 1. overview */
// [technique, what it does (short), where it shows up, file, longer explanation]
const TECHNIQUES = [
  ["Rojak normalisation", "Short forms, negation, typos", "Every message", "normaliser.py", "Expands brp → berapa, keeps “tak panas” different from “panas”, protects order IDs and sizes, and asks before fixing an unknown word (Damerau-Levenshtein distance + nearby words)."],
  ["TF-IDF (word + character)", "Text → numbers", "All classifiers, review search", "learning.py", "Word n-grams capture meaning; 2–5 letter chunks survive typos, so “kaim” still matches “kain”."],
  ["Logistic Regression", "Topic, intent, sentiment", "Understanding questions", "dialogue.py", "Gives a probability per class; below the confidence threshold the keyword rules take over."],
  ["Keyword rules", "Fallback + policy questions", "When the model is unsure", "dialogue.py", "Transparent word lists, plus a few precise rules for policy, complaint and comparison questions."],
  ["spaCy NER", "Product, colour, size…", "Finding details", "rojak_ner.py", "A trained spaCy model when available, always backed by EntityRuler patterns."],
  ["Emotion detection", "Frustrated, angry, happy…", "Apology + staff hand-off", "emotion.py", "Review-trained classifier + bilingual cue words with negation + intensity (!!!, CAPS, stretched words, emojis)."],
  ["Knowledge base", "Facts, policies, guides", "Answers first", "shop_facts.json", "Verified materials, size charts, care, policies and step-by-step guides for ordering, paying, cancelling and returns."],
  ["Review retrieval", "Cosine similarity", "Evidence under answers", "nlp_engine.py", "Finds the customer reviews closest to the question and quotes the most relevant sentence."],
  ["Dialogue memory", "Product / order in focus", "“What about the red one?”", "dialogue.py", "Remembers what is being discussed and any question waiting for an answer."],
  ["Recommendation", "Content-based scoring", "“Recommend a baju”", "dialogue.py", "Scores occasion, colour, budget and comfort against the catalogue and explains the choice."],
  ["Sentiment + guided LDA", "Review analysis", "Retrieval & other NLP tab", "nlp_engine.py", "Star ratings as proxy sentiment labels; LDA themes guided by bilingual synonyms and shop stop-words."],
  ["Speech-to-text", "Malaysian Whisper", "Voice button", "web_app.py", "mesolitica/malaysian-whisper-base; the customer edits the transcript before sending."],
];
async function loadOverview() {
  const root = $("#techniques"); root.replaceChildren();
  root.append(table(["Technique", "Does", "Used for", "File"], TECHNIQUES.map(([name, does, used, file]) => [name, does, used, file])));
  const more = el("details", "explain subtle");
  more.append(el("summary", "", "How each technique works"));
  const list = el("dl");
  TECHNIQUES.forEach(([name, , , , detail]) => list.append(el("dt", "", name), el("dd", "", detail)));
  more.append(list); root.append(more);
  try {
    const r = await api("/api/admin/overview");
    const mode = $("#ner-mode");
    mode.textContent = r.ner.trained_model_loaded ? "NER: trained model" : (r.ner.mode === "unavailable" ? "NER unavailable" : "NER: EntityRuler only");
    mode.className = "pill " + (r.ner.trained_model_loaded ? "ok" : "warn");
    mode.title = r.ner.note || "";
    const stats = $("#overview-stats");
    [[r.reviews, "reviews"], [r.intents.length, "intents"], [r.dictionary_entries, "slang entries"]]
      .forEach(([value, label]) => { const chip = el("span", "stat-chip"); chip.append(el("b", "", String(value)), document.createTextNode(" " + label)); stats.append(chip); });
  } catch (error) { $("#ner-mode").textContent = "Status unavailable: " + error.message; }
}

/* ------------------------------------------------------------ 2. aspect classifier */
function renderAspect(r) {
  const root = $("#aspect-results"); root.replaceChildren();
  if (!r) { message(root, "No evaluation has been run yet. Select Run evaluation to score the three approaches."); return; }
  const info = el("div", "info-line");
  const counts = ASPECTS.map(a => `${a} ${r.class_counts?.[a] ?? "?"}`).join(" · ");
  [["Evaluated", when(r.created_at)], ["Test set", `${r.test_examples} questions`], ["Class counts", counts], ["Training examples", r.training_examples]].forEach(([k, v]) => {
    const span = el("span"); span.append(el("b", "", k + ": "), document.createTextNode(v)); info.append(span);
  });
  root.append(info);
  const best = Object.fromEntries(METRICS.map(([key]) => [key, Math.max(...MODELS.map(m => r.three_models[m.key][key]))]));
  const rows = METRICS.map(([key, label]) => [label, ...MODELS.map(m => {
    const value = r.three_models[m.key][key], span = el("span", value === best[key] ? "best" : "", pct(value)); return span;
  })]);
  root.append(el("h3", "", "Three-model comparison (same held-out test set)"));
  root.append(table(["Metric", ...MODELS.map(m => m.name)], rows, [1, 2, 3]));
  root.append(el("p", "muted", "Bold = best score for that metric."));
  groupedBars(root, { title: "Aspect classifier: scores by approach", categories: METRICS.map(m => m[1]),
    series: MODELS.map(m => ({ name: m.name, color: m.color, values: METRICS.map(([key]) => r.three_models[m.key][key]) })) });

  const pick = el("div", "row"); const label = el("label", "", "Show per-class results for");
  const select = el("select"); MODELS.forEach(m => select.append(new Option(m.name, m.key, false, m.key === "hybrid")));
  label.append(select); pick.append(label); root.append(pick);
  const detail = el("div"); root.append(detail);
  const draw = () => {
    detail.replaceChildren();
    const model = r.three_models[select.value], report = model.report || {};
    detail.append(el("h3", "", "Per-class precision, recall and F1 · " + MODELS.find(m => m.key === select.value).name));
    detail.append(table(["Class", "Precision", "Recall", "F1", "Support"], ASPECTS.map(a => [a, pct(report[a]?.precision || 0), pct(report[a]?.recall || 0), pct(report[a]?.["f1-score"] || 0), String(report[a]?.support ?? 0)]), [1, 2, 3, 4]));
    heatmap(detail, model.confusion_matrix, r.labels || ASPECTS, "Confusion matrix · " + MODELS.find(m => m.key === select.value).name);
  };
  select.addEventListener("change", draw); draw();
}

/* ------------------------------------------------------------ 3. learning loop */
function renderLearning(r) {
  const root = $("#learning-results"); root.replaceChildren();
  if (!r) { message(root, "Run the evaluation in the Aspect classifier tab to compare the seed-only model with the model trained on approved corrections."); return; }
  const info = el("div", "info-line");
  [["Approved corrections used", r.approved_corrections], ["Training examples", `${r.training_examples} (seed ${r.training_examples - r.approved_corrections})`], ["Test set", `${r.test_examples} questions (same for both)`], ["Evaluated", when(r.created_at)]].forEach(([k, v]) => {
    const span = el("span"); span.append(el("b", "", k + ": "), document.createTextNode(v)); info.append(span);
  });
  root.append(info);
  if (!r.approved_corrections) {
    root.append(el("p", "empty", "No admin-approved corrections yet, so both models are trained on the same seed examples. Any difference below comes only from approved vocabulary, not from learning."));
  }
  root.append(table(["Metric", "Seed-only model", "After approved corrections", "Change"],
    [["Accuracy", "accuracy"], ["Macro F1", "macro_f1"]].map(([label, key]) => {
      const diff = r.learned[key] - r.baseline[key];
      return [label, pct(r.baseline[key]), pct(r.learned[key]), (diff >= 0 ? "+" : "") + (diff * 100).toFixed(1) + " pts"];
    }), [1, 2, 3]));
  groupedBars(root, { title: "Before vs after approved corrections (TF-IDF + Logistic Regression)", categories: ["Accuracy", "Macro F1"],
    series: [{ name: "Seed-only", color: "var(--series-1)", values: [r.baseline.accuracy, r.baseline.macro_f1] },
             { name: "After approved corrections", color: "var(--series-2)", values: [r.learned.accuracy, r.learned.macro_f1] }] });
}

async function loadQueue() {
  const root = $("#queue"); root.textContent = "Loading…";
  try {
    const pending = (await api("/api/admin/feedback")).feedback.filter(row => row.status === "pending");
    root.replaceChildren();
    if (!pending.length) { message(root, "Nothing waiting. Customer feedback from the storefront appears here."); return; }
    pending.forEach(row => {
      const item = el("article", "item");
      const kind = row.kind === "slang" ? "Slang suggestion" : row.kind === "unhelpful" ? "Marked unhelpful" : "Correction";
      item.append(el("div", "badge", `${kind} · #${row.id} · ${when(row.created_at)}`));
      const controls = el("div", "row");
      const field = (labelText, node) => { const wrap = el("div"); wrap.append(el("label", "", labelText), node); controls.append(wrap); return node; };
      let slangTerm, slangMeaning, aspect, term, vocab;
      if (row.kind === "slang") {
        item.append(el("div", "question", `“${row.slang_term}” means “${row.slang_meaning}”`));
        if (row.question && row.question !== row.slang_term) item.append(el("div", "answer", "From the question: " + row.question));
        slangTerm = field("Word", Object.assign(el("input"), { value: row.slang_term || "" }));
        slangMeaning = field("Normalise to", Object.assign(el("input"), { value: row.slang_meaning || "" }));
      } else {
        item.append(el("div", "question", row.question));
        if (row.answer) item.append(el("div", "answer", "Assistant said: " + row.answer));
        if (row.reason) item.append(el("div", "answer", "Reason: " + ({ wrong: "wrong or incomplete answer", word: "misunderstood a word", other: "something else" }[row.reason] || row.reason)));
        if (row.correction) item.append(el("div", "answer", "Customer's suggestion: " + row.correction));
        item.append(el("div", "muted", "Classifier guess: " + (row.predicted_aspect || "uncertain")));
        aspect = field("Training label", el("select"));
        aspect.append(new Option("No training label", ""));
        ASPECTS.forEach(a => aspect.append(new Option(a, a, false, a === row.predicted_aspect)));
        term = field("Optional aspect phrase", Object.assign(el("input"), { placeholder: "e.g. bahang" }));
        vocab = field("Phrase means", el("select")); ASPECTS.forEach(a => vocab.append(new Option(a, a)));
      }
      const approve = el("button", "", "Approve"), reject = el("button", "reject", "Reject");
      const decide = async decision => {
        try {
          await api("/api/admin/review", { id: row.id, decision, corrected_aspect: aspect ? aspect.value : null,
            vocab_term: term && term.value.trim() ? term.value.trim() : null, vocab_aspect: term && term.value.trim() ? vocab.value : null,
            slang_term: slangTerm ? slangTerm.value.trim() : null, slang_meaning: slangMeaning ? slangMeaning.value.trim() : null });
          await Promise.all([loadQueue(), loadSummary(), loadSlang()]);
        } catch (error) { item.append(el("p", "muted", "Could not save: " + error.message)); }
      };
      approve.addEventListener("click", () => decide("approved")); reject.addEventListener("click", () => decide("rejected"));
      item.append(controls, approve, reject); root.append(item);
    });
  } catch (error) { message(root, "Could not load the queue: " + error.message, "muted"); }
}

async function loadSlang() {
  const root = $("#slang-table");
  try {
    const entries = (await api("/api/admin/slang")).entries;
    const approved = entries.filter(e => e.category === "approved slang");
    root.replaceChildren(el("p", "muted", `${entries.length} mappings · ${approved.length} approved from customer feedback`));
    root.append(table(["Customer wrote", "Normalised to", "Type", "Source"], entries.map(e => [e.term, e.normalised, e.category, e.source])));
  } catch (error) { message(root, error.message, "muted"); }
}

async function loadTickets() {
  const root = $("#tickets");
  try {
    const tickets = (await api("/api/admin/tickets")).tickets;
    if (!tickets.length) { message(root, "No messages to staff yet."); return; }
    root.replaceChildren(table(["#", "Topic", "Order", "Message", "Contact", "Received"], tickets.map(t => [String(t.id), t.category, t.order_id || "—", t.message, t.contact || "—", when(t.created_at)])));
  } catch (error) { message(root, error.message, "muted"); }
}

/* ------------------------------------------------------------ 4. retrieval and other NLP */
function renderRetrieval(r, history) {
  const root = $("#retrieval-results"); root.replaceChildren();
  if (!r) { message(root, "No retrieval evaluation has been run yet."); return; }
  const info = el("div", "info-line");
  [["Evaluated", when(r.created_at)], ["Test queries", r.query_count], ["Top K", r.top_k]].forEach(([k, v]) => { const s = el("span"); s.append(el("b", "", k + ": "), document.createTextNode(v)); info.append(s); });
  root.append(info);
  root.append(table(["Metric", "Score"], [["Precision@5", pct(r.precision_at_5)], ["Recall@5", pct(r.recall_at_5)], ["MRR", r.mrr.toFixed(3)]], [1]));
  hBars(root, { title: "Retrieval quality (0–1)", rows: [
    { label: "Precision@5", value: r.precision_at_5, display: pct(r.precision_at_5) },
    { label: "Recall@5", value: r.recall_at_5, display: pct(r.recall_at_5) },
    { label: "MRR", value: r.mrr, display: r.mrr.toFixed(3) }] });
  const details = el("details", "explain"); details.append(el("summary", "", "Per-query results"));
  details.append(table(["Query", "Relevant reviews", "Top-5 retrieved IDs", "Hits", "P@5", "R@5", "RR"], r.results.map(q => [q.query, String(q.relevant_review_ids.length), q.retrieved_review_ids.join(", "), `${q.relevant_found}/5`, pct(q.precision_at_5), pct(q.recall_at_5), q.mrr.toFixed(2)]), [1, 3, 4, 5, 6]));
  root.append(details);
  if (history?.length > 1) {
    const h = el("details", "explain"); h.append(el("summary", "", "Earlier runs"));
    h.append(table(["Run", "P@5", "R@5", "MRR", "Queries"], history.map(x => [when(x.created_at), pct(x.precision_at_5), pct(x.recall_at_5), x.mrr.toFixed(3), String(x.query_count)]), [1, 2, 3, 4]));
    root.append(h);
  }
}

async function runSentiment() {
  const root = $("#sentiment-results"); root.textContent = "Analysing…";
  try {
    const r = await api("/api/admin/sentiment"); root.replaceChildren();
    root.append(el("p", "", `${r.total_reviews} reviews · ${r.labelled_reviews} with a usable star rating. ${r.label_definition}`));
    hBars(root, { title: "Review sentiment distribution (proxy labels from star ratings)", rows: ["positive", "neutral", "negative", "unknown"].map(label => ({
      label: label === "unknown" ? "no rating" : label, value: r.distribution[label] || 0, display: String(r.distribution[label] || 0),
      extra: label === "unknown" ? "" : (r.percentages[label] || 0).toFixed(1) + "% of rated reviews" })) });
    root.append(table(["Proxy label", "Reviews", "Share of rated"], ["positive", "neutral", "negative"].map(l => [l, String(r.distribution[l] || 0), (r.percentages[l] || 0).toFixed(1) + "%"]), [1, 2]));
    const e = r.evaluation, details = el("details", "explain"); details.append(el("summary", "", "Text sentiment classifier (TF-IDF + Logistic Regression) evaluated against the proxy labels"));
    if (!e.available) details.append(el("p", "", e.note));
    else {
      details.append(el("p", "muted", `Train ${e.training_examples} · held-out test ${e.test_examples}. ${e.note}`));
      details.append(table(["Metric", "Score"], [["Accuracy", pct(e.accuracy)], ["Macro precision", pct(e.macro_precision)], ["Macro recall", pct(e.macro_recall)], ["Macro F1", pct(e.macro_f1)]], [1]));
      heatmap(details, e.confusion_matrix, e.labels, "Sentiment confusion matrix");
    }
    root.append(details);
  } catch (error) { message(root, error.message, "muted"); }
}

async function runTopics() {
  const root = $("#topic-results"); root.textContent = "Running LDA…";
  try {
    const r = await api("/api/admin/topics"); root.replaceChildren();
    if (r.error) { message(root, r.error, "muted"); return; }
    root.append(el("p", "", `${r.document_count} reviews · ${r.topics.length} themes · ${r.reviews_in_multiple_themes} reviews counted in more than one theme (membership ≥ ${Math.round(r.membership_threshold * 100)}% of a review's topic mix).`));
    hBars(root, { title: "Reviews per theme (a review can count in several)", color: "var(--series-3)",
      rows: r.topics.map(tp => ({ label: `Theme ${tp.topic}: ${tp.keywords.slice(0, 2).join(", ")}`, value: tp.review_count, display: String(tp.review_count), extra: tp.keywords.join(", ") })) });
    r.topics.forEach(tp => {
      const box = el("div", "topic"); box.append(el("strong", "", `Theme ${tp.topic} · ${tp.review_count} reviews`));
      const chips = el("div", "chips"); tp.keywords.forEach(k => chips.append(el("span", "", k))); box.append(chips);
      tp.examples.forEach(ex => box.append(el("blockquote", "", `#${ex.review_id} (${Math.round(ex.weight * 100)}% this theme): ${ex.text}`)));
      root.append(box);
    });
    const details = el("details", "explain"); details.append(el("summary", "", "Method and limits"), el("p", "", r.method), el("p", "", r.note)); root.append(details);
  } catch (error) { message(root, error.message, "muted"); }
}

async function runEmotion(event) {
  event?.preventDefault();
  const root = $("#emotion-results"), text = $("#emotion-input").value.trim();
  if (!text) { message(root, "Enter a message to analyse.", "muted"); return; }
  root.textContent = "Analysing…";
  try {
    const r = await api("/api/admin/emotion", { text }); root.replaceChildren();
    const info = el("div", "info-line");
    [["Label", r.label], ["Emotion", r.emotion], ["Intensity", Math.round(r.intensity * 100) + "%"]].forEach(([k, v]) => { const span = el("span"); span.append(el("b", "", k + ": "), document.createTextNode(v)); info.append(span); });
    root.append(info);
    root.append(table(["Signal", "Value"], [["Cues found", r.cues.join(", ") || "none"],
      ["Classifier (trained on reviews)", Object.entries(r.classifier).map(([k, v]) => `${k} ${Math.round(v * 100)}%`).join(" · ")]]));
    hBars(root, { title: "Sentiment classifier probabilities", rows: ["negative", "neutral", "positive"].map(k => ({ label: k, value: r.classifier[k] || 0, display: Math.round((r.classifier[k] || 0) * 100) + "%" })) });
  } catch (error) { message(root, error.message, "muted"); }
}

async function runNer(event) {
  event?.preventDefault();
  const root = $("#ner-results"), text = $("#ner-input").value.trim();
  if (!text) { message(root, "Enter a sentence to analyse.", "muted"); return; }
  root.textContent = "Extracting…";
  try {
    const r = await api("/api/admin/ner", { text }); root.replaceChildren();
    const sentence = el("div", "ner-sentence"); let cursor = 0;
    r.entities.forEach(ent => {
      if (ent.start_char < cursor) return;
      sentence.append(document.createTextNode(text.slice(cursor, ent.start_char)));
      const mark = el("mark", "ent", text.slice(ent.start_char, ent.end_char)); mark.append(el("small", "", ent.label)); sentence.append(mark);
      cursor = ent.end_char;
    });
    sentence.append(document.createTextNode(text.slice(cursor))); root.append(sentence);
    if (!r.entities.length) root.append(el("p", "muted", "No entities found. Try mentioning a product, colour, size, material or platform."));
    else root.append(table(["Entity", "Label", "Characters"], r.entities.map(e => [e.text, e.label, `${e.start_char}–${e.end_char}`])));
    root.append(el("p", "muted", r.trained_model_loaded ? "Trained spaCy NER + EntityRuler." : "EntityRuler fallback only. Run python train_ner.py and restart to load the trained model."));
  } catch (error) { message(root, error.message, "muted"); }
}

async function loadLanguage() {
  const root = $("#language-results");
  try {
    const r = await api("/api/admin/language"); root.replaceChildren();
    root.append(el("p", "", `Total reviews: ${r.total_reviews}. Method: ${r.method} (heuristic).`));
    const labels = Object.keys(r.counts);
    hBars(root, { title: "Estimated language mix of the review dataset", rows: labels.map(l => ({ label: l, value: r.counts[l], display: r.percentages[l] + "%", extra: r.counts[l] + " reviews" })) });
    root.append(table(["Estimated language", "Reviews", "Share"], labels.map(l => [l, String(r.counts[l]), r.percentages[l] + "%"]), [1, 2]));
    const details = el("details", "explain"); details.append(el("summary", "", "20-review sample for a manual check"), el("p", "muted", r.note));
    details.append(table(["Review", "Estimated", "Text"], r.audit_sample.map(s => [s.review_id, s.predicted_language, s.review])));
    root.append(details);
  } catch (error) { message(root, error.message, "muted"); }
}

/* ------------------------------------------------------------ 5. clear chat history */
function setupReset() {
  const actions = $("#reset-actions"), status = $("#reset-status");
  const start = () => {
    actions.replaceChildren();
    const confirm = el("button", "danger", "Yes, clear it"), cancel = el("button", "secondary", "Cancel");
    actions.append(el("span", "muted", "Clear the chat saved in this browser?"), confirm, cancel);
    cancel.addEventListener("click", restore);
    confirm.addEventListener("click", async () => {
      const sessionId = window.ChatStore.clear(localStorage);
      try { if (sessionId) await api("/api/chat/reset", { session_id: sessionId }); } catch (_) {}
      status.textContent = "Done. This browser's chat history was cleared; the next chat starts with a fresh greeting. Feedback, vocabulary, evaluations and reviews were not changed.";
      restore();
    });
    confirm.focus();
  };
  const restore = () => { actions.replaceChildren(); const button = el("button", "danger", "Clear this browser's chat history"); button.type = "button"; button.addEventListener("click", start); actions.append(button); };
  $("#clear-history").addEventListener("click", start);
}

/* ------------------------------------------------------------ wiring */
async function runEvaluation() {
  const button = $("#evaluate"); button.disabled = true; button.textContent = "Evaluating…";
  try { const r = await api("/api/admin/evaluate", {}); renderAspect(r); renderLearning(r); loadSummary(); }
  catch (error) { message($("#aspect-results"), "Evaluation failed: " + error.message, "muted"); }
  finally { button.disabled = false; button.textContent = "Run evaluation"; }
}
async function runRetrieval() {
  const button = $("#evaluate-retrieval"); button.disabled = true;
  try { const r = await api("/api/admin/evaluate-retrieval", {}); renderRetrieval(r, r.history); }
  catch (error) { message($("#retrieval-results"), error.message, "muted"); }
  finally { button.disabled = false; }
}

$("#evaluate").addEventListener("click", runEvaluation);
$("#evaluate-retrieval").addEventListener("click", runRetrieval);
$("#analyse-sentiment").addEventListener("click", runSentiment);
$("#analyse-topics").addEventListener("click", runTopics);
$("#ner-form").addEventListener("submit", runNer);
$("#emotion-form").addEventListener("submit", runEmotion);
$("#refresh").addEventListener("click", () => { loadQueue(); loadSlang(); loadTickets(); loadSummary(); });
$("#admin-logout").addEventListener("click", async () => { try { await api("/api/admin/logout", {}); } catch (_) {} window.location.href = "/"; });
setupReset();

/* Tab bar: one section at a time; the open tab is kept in the address (#aspect) so refresh stays put. */
function setupTabs() {
  const tabs = [...document.querySelectorAll('.tab-bar [role="tab"]')];
  const show = (id, focus = false) => {
    if (!tabs.some(t => t.getAttribute("aria-controls") === id)) id = "overview";
    tabs.forEach(tab => {
      const on = tab.getAttribute("aria-controls") === id;
      tab.setAttribute("aria-selected", String(on)); tab.tabIndex = on ? 0 : -1;
      document.getElementById(tab.getAttribute("aria-controls")).hidden = !on;
      if (on && focus) tab.focus();
    });
    if (location.hash !== "#" + id) history.replaceState(null, "", "#" + id);
  };
  tabs.forEach((tab, i) => {
    tab.addEventListener("click", () => show(tab.getAttribute("aria-controls")));
    tab.addEventListener("keydown", e => {
      const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (step) { e.preventDefault(); show(tabs[(i + step + tabs.length) % tabs.length].getAttribute("aria-controls"), true); }
    });
  });
  show(location.hash.slice(1) || "overview");

  // Sub-tabs inside the Retrieval tab.
  const bar = document.querySelector(".sub-tabs"), panels = [...document.querySelectorAll(".sub-panel")];
  const pick = id => panels.forEach(panel => {
    panel.hidden = panel.id !== id;
    bar.querySelector(`[aria-controls="${panel.id}"]`).setAttribute("aria-selected", String(panel.id === id));
  });
  panels.forEach(panel => {
    const button = el("button", "", panel.dataset.label); button.type = "button";
    button.setAttribute("role", "tab"); button.setAttribute("aria-controls", panel.id);
    button.addEventListener("click", () => pick(panel.id)); bar.append(button);
  });
  pick(panels[0].id);
}
setupTabs();

(async function start() {
  loadSummary(); loadOverview(); loadQueue(); loadSlang(); loadTickets(); loadLanguage(); runNer(); runEmotion();
  try { const latest = (await api("/api/admin/evaluation/latest")).evaluation; renderAspect(latest); renderLearning(latest); } catch (_) { renderAspect(null); renderLearning(null); }
  try { const r = await api("/api/admin/retrieval/latest"); renderRetrieval(r.evaluation, r.history); } catch (_) {}
})();
