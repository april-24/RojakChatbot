/* Browser chat history for one device.
 * The storefront saves the conversation under rojak-chat-v1; the admin page
 * can clear it. Other open tabs listen for the change and start fresh.
 * Works in the browser (window.ChatStore) and in Node tests (module.exports). */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.ChatStore = api;
})(typeof self !== "undefined" ? self : this, function () {
  const KEY = "rojak-chat-v1";
  const MAX_MESSAGES = 40;

  function newSessionId() {
    const random = (typeof crypto !== "undefined" && crypto.randomUUID)
      ? crypto.randomUUID()
      : Math.random().toString(36).slice(2) + Date.now().toString(36);
    return "chat-" + random;
  }

  function fresh() {
    return { messages: [], lastOpen: 0, sessionId: newSessionId() };
  }

  function load(storage) {
    try {
      const data = JSON.parse(storage.getItem(KEY) || "null");
      if (data && Array.isArray(data.messages)) {
        return { messages: data.messages, lastOpen: Number(data.lastOpen) || 0, sessionId: data.sessionId || newSessionId() };
      }
    } catch (_) { /* unreadable history starts fresh */ }
    return fresh();
  }

  function save(storage, state) {
    try {
      storage.setItem(KEY, JSON.stringify({
        messages: state.messages.slice(-MAX_MESSAGES), lastOpen: state.lastOpen, sessionId: state.sessionId
      }));
      return true;
    } catch (_) { return false; }
  }

  /* Removes only this browser's chat. Returns the old session ID so the server can forget that conversation's memory. */
  function clear(storage) {
    let sessionId = null;
    try { sessionId = (JSON.parse(storage.getItem(KEY) || "null") || {}).sessionId || null; } catch (_) {}
    try { storage.removeItem(KEY); } catch (_) {}
    return sessionId;
  }

  /* Calls onCleared when another tab removes the chat history (or clears all storage). */
  function watch(target, onCleared) {
    const handler = (event) => {
      if (event.key === null || (event.key === KEY && event.newValue === null)) onCleared();
    };
    target.addEventListener("storage", handler);
    return () => target.removeEventListener("storage", handler);
  }

  return { KEY, MAX_MESSAGES, newSessionId, fresh, load, save, clear, watch };
});
