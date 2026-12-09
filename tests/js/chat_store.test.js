// Run with: node --test tests/js/chat_store.test.js
const test = require("node:test");
const assert = require("node:assert/strict");
const { EventEmitter } = require("node:events");
const ChatStore = require("../../web/chat_store.js");

function memoryStorage() {
  const data = new Map();
  return {
    getItem: key => (data.has(key) ? data.get(key) : null),
    setItem: (key, value) => data.set(key, String(value)),
    removeItem: key => data.delete(key),
    keys: () => [...data.keys()]
  };
}

test("saves and reloads the chat with its session ID", () => {
  const storage = memoryStorage();
  const state = { messages: [{ role: "customer", text: "hai" }], lastOpen: 5, sessionId: "chat-1" };
  assert.equal(ChatStore.save(storage, state), true);
  assert.deepEqual(ChatStore.load(storage), state);
});

test("keeps only the latest 40 messages", () => {
  const storage = memoryStorage();
  const messages = Array.from({ length: 55 }, (_, i) => ({ role: "customer", text: String(i) }));
  ChatStore.save(storage, { messages, lastOpen: 0, sessionId: "chat-1" });
  const loaded = ChatStore.load(storage);
  assert.equal(loaded.messages.length, 40);
  assert.equal(loaded.messages[0].text, "15");
});

test("clear removes only rojak-chat-v1 and returns the old session ID", () => {
  const storage = memoryStorage();
  storage.setItem("rojak-ui-lang", "ms");
  ChatStore.save(storage, { messages: [{ role: "assistant", text: "Hi" }], lastOpen: 1, sessionId: "chat-old" });
  assert.equal(ChatStore.clear(storage), "chat-old");
  assert.equal(storage.getItem(ChatStore.KEY), null);
  assert.deepEqual(storage.keys(), ["rojak-ui-lang"]);
});

test("after clearing, the next load starts fresh with a new session", () => {
  const storage = memoryStorage();
  ChatStore.save(storage, { messages: [{ role: "assistant", text: "Hi" }], lastOpen: 9, sessionId: "chat-old" });
  ChatStore.clear(storage);
  const fresh = ChatStore.load(storage);
  assert.deepEqual(fresh.messages, []);
  assert.equal(fresh.lastOpen, 0);
  assert.notEqual(fresh.sessionId, "chat-old");
});

test("corrupt history is ignored instead of crashing", () => {
  const storage = memoryStorage();
  storage.setItem(ChatStore.KEY, "{not json");
  assert.deepEqual(ChatStore.load(storage).messages, []);
});

test("another open tab is told when the history is cleared", () => {
  const win = new EventEmitter();
  win.addEventListener = (name, fn) => win.on(name, fn);
  win.removeEventListener = (name, fn) => win.off(name, fn);
  let resets = 0;
  const stop = ChatStore.watch(win, () => { resets += 1; });
  win.emit("storage", { key: "rojak-ui-lang", newValue: "en" });
  win.emit("storage", { key: ChatStore.KEY, newValue: "{\"messages\":[]}" });
  assert.equal(resets, 0);
  win.emit("storage", { key: ChatStore.KEY, newValue: null });
  win.emit("storage", { key: null, newValue: null });
  assert.equal(resets, 2);
  stop();
  win.emit("storage", { key: ChatStore.KEY, newValue: null });
  assert.equal(resets, 2);
});
