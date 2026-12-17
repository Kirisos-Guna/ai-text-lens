const $ = (id) => document.getElementById(id);
const FIELDS = ["autoScan", "showHuman", "threshold", "serverUrl", "excludedSites"];

async function activeTab() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab;
}

async function toTab(msg) {
  const tab = await activeTab();
  try {
    return await chrome.tabs.sendMessage(tab.id, msg);
  } catch {
    return null; // chrome:// pages, the Web Store and PDFs cannot run content scripts
  }
}

function render(res) {
  if (!res) {
    $("msg").textContent = "This page cannot be scanned (browser or store page). Reload the tab if you just installed the extension.";
    $("msg").className = "msg err";
    return;
  }
  const s = res.summary;
  $("aiShare").textContent = s.total ? s.aiShare + "%" : "–";
  $("flagged").textContent = s.total ? s.flagged : "–";
  $("total").textContent = s.total || "–";
  $("msg").className = s.error ? "msg err" : "msg";
  $("msg").textContent = s.error
    ? `Server error: ${s.error}`
    : s.pending
    ? `Scanning… ${s.pending} paragraphs left`
    : res.active
    ? s.total ? "Scroll down to scan more of the page." : "No paragraphs of 12+ words found yet."
    : "";
  const ol = $("top");
  ol.replaceChildren(
    ...s.top.map((t) => {
      const li = document.createElement("li");
      const b = document.createElement("b");
      b.textContent = Math.round(t.score * 100) + "% ";
      li.append(b, t.text + "…");
      li.onclick = () => toTab({ type: "jump", id: t.id });
      return li;
    })
  );
}

async function refresh() {
  render(await toTab({ type: "status" }));
}

$("scan").onclick = async () => {
  render(await toTab({ type: "scan" }));
  const timer = setInterval(refresh, 700);
  setTimeout(() => clearInterval(timer), 60000);
};
$("clear").onclick = async () => render(await toTab({ type: "clear" }));

// -------- settings
(async () => {
  const s = (await chrome.runtime.sendMessage({ type: "settings" })).data;
  $("autoScan").checked = s.autoScan;
  $("showHuman").checked = s.showHuman;
  $("threshold").value = s.threshold;
  $("thresholdOut").textContent = Math.round(s.threshold * 100) + "%";
  $("serverUrl").value = s.serverUrl;
  $("excludedSites").value = (s.excludedSites || []).join("\n");

  for (const id of FIELDS) {
    $(id).addEventListener("change", () => {
      const el = $(id);
      let v = el.type === "checkbox" ? el.checked : el.value;
      if (id === "threshold") v = Number(v);
      if (id === "excludedSites") v = v.split("\n").map((x) => x.trim()).filter(Boolean);
      chrome.storage.sync.set({ [id]: v });
    });
  }
  $("threshold").addEventListener("input", (e) => ($("thresholdOut").textContent = Math.round(e.target.value * 100) + "%"));

  const h = await chrome.runtime.sendMessage({ type: "health" });
  $("status").className = "dot " + (h.ok && h.data.status === "ok" ? "ok" : "down");
  $("status").title = h.ok ? `Server OK · ${h.data.device} · ${h.data.adapter}` : `Server unreachable: ${h.error}`;
  refresh();
})();
