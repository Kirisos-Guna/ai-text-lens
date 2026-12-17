// AI Text Lens - service worker.
// All network calls go through here so pages' CSP / mixed-content rules never block them.

const DEFAULTS = {
  serverUrl: "http://127.0.0.1:8000",
  autoScan: false,
  threshold: 0.7,
  showHuman: false,
  excludedSites: [],
};

async function settings() {
  return { ...DEFAULTS, ...(await chrome.storage.sync.get(Object.keys(DEFAULTS))) };
}

async function callApi(path, body) {
  const { serverUrl } = await settings();
  const res = await fetch(serverUrl.replace(/\/$/, "") + path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) throw new Error(`Server returned ${res.status}`);
  return res.json();
}

chrome.runtime.onInstalled.addListener(async () => {
  const current = await chrome.storage.sync.get(null);
  await chrome.storage.sync.set({ ...DEFAULTS, ...current });
  chrome.contextMenus.create({
    id: "atl-check-selection",
    title: "Check selected text for AI writing",
    contexts: ["selection"],
  });
});

chrome.contextMenus.onClicked.addListener((info, tab) => {
  if (info.menuItemId === "atl-check-selection" && tab?.id) {
    chrome.tabs.sendMessage(tab.id, { type: "check-selection", text: info.selectionText || "" });
  }
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  (async () => {
    try {
      if (msg.type === "detect") {
        sendResponse({ ok: true, data: await callApi("/detect", msg.body) });
      } else if (msg.type === "health") {
        sendResponse({ ok: true, data: await callApi("/health") });
      } else if (msg.type === "badge" && sender.tab?.id) {
        const { flagged, total } = msg;
        chrome.action.setBadgeText({ tabId: sender.tab.id, text: total ? String(flagged) : "" });
        chrome.action.setBadgeBackgroundColor({
          tabId: sender.tab.id,
          color: flagged ? "#d93025" : "#188038",
        });
        sendResponse({ ok: true });
      } else if (msg.type === "settings") {
        sendResponse({ ok: true, data: await settings() });
      }
    } catch (e) {
      sendResponse({ ok: false, error: String(e.message || e) });
    }
  })();
  return true; // keep the channel open for the async response
});
