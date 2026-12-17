// AI Text Lens - content script. Finds paragraphs on any page, scores them and highlights them.
(() => {
  if (window.__aiTextLens) return;
  window.__aiTextLens = true;

  const MIN_WORDS = 12;
  const BATCH = 16;
  const SKIP = "script,style,noscript,textarea,input,select,code,pre,nav,header,footer,[contenteditable=''],[contenteditable='true'],.atl-tip,.atl-toast";
  const BLOCK_TAGS = new Set(["P", "LI", "BLOCKQUOTE", "DD", "TD", "FIGCAPTION", "ARTICLE", "SECTION", "DIV", "SPAN"]);

  let cfg = { threshold: 0.7, showHuman: false, autoScan: false, excludedSites: [] };
  const state = new Map(); // element -> result | "pending"
  const queue = new Set();
  let flushTimer = null;
  let active = false;
  let lastError = null;

  // ---------------------------------------------------------------- helpers
  const send = (msg) =>
    new Promise((resolve) => chrome.runtime.sendMessage(msg, (r) => resolve(r || { ok: false, error: chrome.runtime.lastError?.message })));

  const words = (t) => (t.match(/\S+/g) || []).length;

  function ownText(el) {
    // Text of the element, ignoring nested block-level children that will be scored on their own.
    let t = "";
    for (const n of el.childNodes) {
      if (n.nodeType === Node.TEXT_NODE) t += n.textContent;
      else if (n.nodeType === Node.ELEMENT_NODE && !isBlockCandidate(n)) t += n.textContent;
    }
    return t.replace(/\s+/g, " ").trim();
  }

  function isBlockCandidate(el) {
    if (!BLOCK_TAGS.has(el.tagName)) return false;
    const d = getComputedStyle(el).display;
    return d === "block" || d === "list-item" || d === "table-cell" || d === "flex" || d === "grid";
  }

  function visible(el) {
    const r = el.getBoundingClientRect();
    return r.width > 50 && r.height > 10 && getComputedStyle(el).visibility !== "hidden";
  }

  function candidates(root = document.body) {
    const out = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT, {
      acceptNode(el) {
        if (el.matches(SKIP)) return NodeFilter.FILTER_REJECT;
        return isBlockCandidate(el) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
      },
    });
    for (let el = walker.currentNode; el; el = walker.nextNode()) {
      if (el === document.body || state.has(el)) continue;
      const text = ownText(el);
      if (words(text) >= MIN_WORDS && visible(el)) out.push(el);
    }
    return out;
  }

  // ------------------------------------------------------------ scanning
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting && !state.has(e.target)) {
          queue.add(e.target);
          io.unobserve(e.target);
        }
      }
      scheduleFlush();
    },
    { rootMargin: "600px 0px" }
  );

  const mo = new MutationObserver(() => {
    clearTimeout(mo._t);
    mo._t = setTimeout(() => active && observeAll(), 800);
  });

  function observeAll() {
    for (const el of candidates()) io.observe(el);
  }

  function scheduleFlush() {
    if (!flushTimer) flushTimer = setTimeout(flush, 250);
  }

  async function flush() {
    flushTimer = null;
    const batch = [...queue].slice(0, BATCH);
    batch.forEach((el) => {
      queue.delete(el);
      state.set(el, "pending");
      el.classList.add("atl-pending");
    });
    if (!batch.length) return;

    const res = await send({ type: "detect", body: { paragraphs: batch.map(ownText) } });
    batch.forEach((el) => el.classList.remove("atl-pending"));
    if (!res.ok) {
      lastError = res.error;
      batch.forEach((el) => state.delete(el));
      toast(`AI Text Lens: cannot reach the detector server (${res.error}). Is the backend running?`);
      return;
    }
    lastError = null;
    res.data.results.forEach((r, i) => {
      state.set(batch[i], r);
      if (r) paint(batch[i], r);
    });
    updateBadge();
    if (queue.size) scheduleFlush();
  }

  // ------------------------------------------------------------ painting
  function level(score) {
    if (score >= cfg.threshold) return "ai";
    if (score >= cfg.threshold - 0.3) return "mixed";
    return "human";
  }

  function paint(el, r) {
    el.classList.remove("atl-ai", "atl-mixed", "atl-human");
    const lv = level(r.score);
    if (lv === "human" && !cfg.showHuman) return;
    el.classList.add("atl-" + lv);
    el.dataset.atlScore = Math.round(r.score * 100);
  }

  function repaintAll() {
    for (const [el, r] of state) if (r && r !== "pending") paint(el, r);
    updateBadge();
  }

  function summary() {
    const scored = [...state.entries()].filter(([, r]) => r && r !== "pending");
    const flagged = scored.filter(([, r]) => r.score >= cfg.threshold);
    const totalWords = scored.reduce((a, [el]) => a + words(ownText(el)), 0);
    const aiWords = flagged.reduce((a, [el]) => a + words(ownText(el)), 0);
    return {
      total: scored.length,
      flagged: flagged.length,
      mixed: scored.filter(([, r]) => level(r.score) === "mixed").length,
      aiShare: totalWords ? Math.round((aiWords / totalWords) * 100) : 0,
      pending: queue.size + [...state.values()].filter((r) => r === "pending").length,
      error: lastError,
      top: flagged
        .sort((a, b) => b[1].score - a[1].score)
        .slice(0, 5)
        .map(([el, r]) => ({ text: ownText(el).slice(0, 140), score: r.score, id: tagId(el) })),
    };
  }

  function tagId(el) {
    if (!el.dataset.atlId) el.dataset.atlId = Math.random().toString(36).slice(2, 9);
    return el.dataset.atlId;
  }

  function updateBadge() {
    const s = summary();
    send({ type: "badge", flagged: s.flagged, total: s.total });
  }

  // ------------------------------------------------------------ tooltip
  const tip = document.createElement("div");
  tip.className = "atl-tip";
  tip.hidden = true;

  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest?.(".atl-ai,.atl-mixed,.atl-human");
    const r = el && state.get(el);
    if (!r || r === "pending") return (tip.hidden = true);
    const pct = (v) => (v == null ? "n/a" : Math.round(v * 100) + "%");
    tip.innerHTML = "";
    const h = document.createElement("strong");
    h.textContent = `${pct(r.score)} likely AI-written`;
    const ul = document.createElement("div");
    ul.className = "atl-tip-rows";
    ul.textContent =
      `Classifier (BERT-LoRA): ${pct(r.classifier)}\n` +
      `Statistical signal: ${pct(r.stats_score)}\n` +
      `Perplexity: ${r.perplexity ?? "n/a"} · Burstiness: ${r.burstiness ?? "n/a"}`;
    const note = document.createElement("em");
    note.textContent = "A probability, not proof. Double-click to see sentence scores.";
    tip.append(h, ul, note);
    if (!tip.isConnected) document.documentElement.appendChild(tip);
    const rect = el.getBoundingClientRect();
    tip.style.top = `${Math.max(8, rect.top - tip.offsetHeight - 8)}px`;
    tip.style.left = `${Math.min(rect.left, innerWidth - 320)}px`;
    tip.hidden = false;
  });
  document.addEventListener("scroll", () => (tip.hidden = true), { passive: true });

  // Sentence-level breakdown on double-click.
  document.addEventListener("dblclick", async (e) => {
    const el = e.target.closest?.(".atl-ai,.atl-mixed,.atl-human");
    if (!el) return;
    const res = await send({ type: "detect", body: { paragraphs: [ownText(el)], sentence_level: true } });
    const r = res.ok && res.data.results[0];
    if (!r || !r.sentences.length) return toast("This paragraph has only one sentence.");
    toast(
      r.sentences.map((s) => `${String(Math.round(s.score * 100)).padStart(3)}%  ${s.text.slice(0, 90)}`).join("\n"),
      12000
    );
  });

  // ------------------------------------------------------------ toast
  let toastEl;
  function toast(text, ms = 5000) {
    toastEl ??= Object.assign(document.createElement("div"), { className: "atl-toast" });
    toastEl.textContent = text;
    document.documentElement.appendChild(toastEl);
    clearTimeout(toastEl._t);
    toastEl._t = setTimeout(() => toastEl.remove(), ms);
  }

  // ------------------------------------------------------------ control
  function start() {
    if (active) return;
    active = true;
    observeAll();
    mo.observe(document.body, { childList: true, subtree: true });
  }

  function clear() {
    active = false;
    mo.disconnect();
    io.disconnect();
    queue.clear();
    for (const el of state.keys()) {
      el.classList.remove("atl-ai", "atl-mixed", "atl-human", "atl-pending", "atl-flash");
      delete el.dataset.atlScore;
    }
    state.clear();
    tip.hidden = true;
    updateBadge();
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg.type === "scan") start();
    if (msg.type === "clear") clear();
    if (msg.type === "jump") {
      const el = document.querySelector(`[data-atl-id="${CSS.escape(msg.id)}"]`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
      el?.classList.add("atl-flash");
      setTimeout(() => el?.classList.remove("atl-flash"), 1600);
    }
    if (msg.type === "check-selection") {
      send({ type: "detect", body: { paragraphs: [msg.text], sentence_level: true } }).then((res) => {
        if (!res.ok) return toast(`Detector server unreachable: ${res.error}`);
        const r = res.data.results[0];
        toast(r ? `Selection: ${Math.round(r.score * 100)}% likely AI-written (${r.label})` : "Select at least 12 words.");
      });
    }
    sendResponse({ ok: true, active, summary: summary() });
  });

  chrome.storage.onChanged.addListener((changes) => {
    for (const [k, v] of Object.entries(changes)) cfg[k] = v.newValue;
    repaintAll();
  });

  send({ type: "settings" }).then((res) => {
    if (!res.ok) return;
    cfg = res.data;
    const excluded = (cfg.excludedSites || []).some((s) => s && location.hostname.endsWith(s));
    if (cfg.autoScan && !excluded) start();
  });
})();
