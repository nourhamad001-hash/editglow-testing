// Minimal test harness for loading frontend/app.js under Node + jsdom.
//
// app.js is plain browser JS with no build step and no module system -- it
// references `document`, `window`, `fetch`, `WebSocket`, `MediaRecorder`,
// etc. as bare globals, and declares its internal functions/state at the
// top level of the file with `const`/`function` (not exported). Node wraps
// every `require()`d file in a non-strict-mode function; an unqualified
// identifier not declared anywhere in that file falls through the scope
// chain to the real Node `global` object. So: populate `global.document`,
// `global.fetch`, etc. with jsdom + mocks BEFORE requiring app.js, and the
// file runs exactly as it would in a browser tab, using those as its DOM
// and network layer. The small `module.exports = {...}` block app.js itself
// adds at its very end (guarded by `typeof module !== "undefined"`, which
// is only ever true under Node -- never in a real browser) is what then
// lets this harness get a handle on its internal `state` object and
// functions.
const fs = require("fs");
const path = require("path");
const { JSDOM } = require("jsdom");

const APP_JS_PATH = path.join(__dirname, "..", "..", "frontend", "app.js");
const INDEX_HTML_PATH = path.join(__dirname, "..", "..", "frontend", "index.html");
const INDEX_HTML = fs.readFileSync(INDEX_HTML_PATH, "utf8");

class FakeWebSocket {
  constructor(url) {
    this.url = url;
    this.readyState = FakeWebSocket.OPEN;
    FakeWebSocket.instances.push(this);
  }
  send(data) {
    this.lastSent = data;
  }
  close() {}
}
FakeWebSocket.OPEN = 1;
FakeWebSocket.CONNECTING = 0;
FakeWebSocket.CLOSED = 3;

class FakeMediaRecorder {
  constructor(stream, opts) {
    // Simulates the browser's own capture call failing synchronously (e.g.
    // a permission revoked mid-session, or the requested mimeType rejected
    // at the last moment) -- used to test beginCaptureNow's capture_failed
    // path. Reset per loadApp() call like the other static knobs below.
    if (FakeMediaRecorder.throwOnConstruct) {
      throw new Error(FakeMediaRecorder.throwOnConstructMessage);
    }
    this.stream = stream;
    this.opts = opts;
    this.state = "inactive";
    this.ondataavailable = null;
    this.onstop = null;
    this._listeners = {};
  }
  start() {
    this.state = "recording";
  }
  // app.js's stopRecordingCapture() uses the standard DOM
  // addEventListener("stop", ..., { once: true }) form (not the onstop
  // property) to wait for the real stop event -- support both here.
  addEventListener(type, handler) {
    (this._listeners[type] = this._listeners[type] || []).push(handler);
  }
  removeEventListener(type, handler) {
    if (!this._listeners[type]) return;
    this._listeners[type] = this._listeners[type].filter((h) => h !== handler);
  }
  _dispatch(type, event) {
    if (type === "stop" && this.onstop) this.onstop(event);
    (this._listeners[type] || []).slice().forEach((h) => h(event));
  }
  // Real MediaRecorder.stop() flushes one last "dataavailable" event BEFORE
  // the "stop" event, and -- critically for the recording-race regression
  // test (fix #1) -- neither of those happens synchronously inside the
  // stop() call itself; they fire on a later microtask/task. The default
  // here (asyncStop=false) still fires synchronously for every test that
  // doesn't care about that distinction, so existing tests are unaffected;
  // set FakeMediaRecorder.asyncStop = true (and optionally
  // asyncStopDelayMs) to simulate the real, asynchronous timing when a test
  // specifically needs to exercise a race around it.
  stop() {
    this.state = "inactive";
    const finish = () => {
      const dataEvent = { data: { size: FakeMediaRecorder.finalChunkSize } };
      if (this.ondataavailable) this.ondataavailable(dataEvent);
      this._dispatch("dataavailable", dataEvent);
      this._dispatch("stop", {});
    };
    if (FakeMediaRecorder.asyncStop) {
      setTimeout(finish, FakeMediaRecorder.asyncStopDelayMs || 0);
    } else {
      finish();
    }
  }
}
FakeMediaRecorder.isTypeSupported = () => true;
FakeMediaRecorder.asyncStop = false;
FakeMediaRecorder.asyncStopDelayMs = 0;
FakeMediaRecorder.finalChunkSize = 1000;
FakeMediaRecorder.throwOnConstruct = false;
FakeMediaRecorder.throwOnConstructMessage = "simulated capture failure";

/**
 * Loads a FRESH instance of app.js (the require cache is cleared every
 * call, since app.js computes some module-level constants -- notably
 * ACCESS_TOKEN -- once, from the jsdom window's URL/sessionStorage, at
 * require time; different tests need different URLs/tokens).
 *
 * @param {object} opts
 * @param {string} [opts.url] -- the page URL app.js sees (its query string
 *   feeds the ACCESS_TOKEN IIFE, exactly like a real `?token=...` link).
 * @param {(url: string, init: object) => object} [opts.fetchImpl] --
 *   receives every apiFetch()/fetch() call; return a plain object shaped
 *   like a minimal Response ({ ok, status, json: async () => ..., text:
 *   async () => ... }). Defaults to an always-ok empty-JSON response.
 */
function loadApp({ url = "https://localhost/", fetchImpl } = {}) {
  const dom = new JSDOM(INDEX_HTML, { url, pretendToBeVisual: true });
  const win = dom.window;

  global.window = win;
  global.document = win.document;
  global.navigator = win.navigator;
  global.location = win.location;
  global.history = win.history;
  global.sessionStorage = win.sessionStorage;
  global.URLSearchParams = win.URLSearchParams;
  global.URL = win.URL;
  global.HTMLCanvasElement = win.HTMLCanvasElement;
  // Deliberately NOT overriding global.performance with jsdom's win.performance:
  // jsdom's Performance.now() does a realm/brand check against its own
  // Window and recurses infinitely when called as a bare global in Node.
  // Node already provides a working global `performance.now()` natively
  // (since Node 16), which is all app.js's adaptive frame-sampling code
  // needs -- so just leave Node's own alone.

  const fetchCalls = [];
  const defaultImpl = () => ({ ok: true, status: 200, json: async () => ({}) });
  global.fetch = (reqUrl, init) => {
    const call = { url: reqUrl, init: init || {} };
    fetchCalls.push(call);
    const impl = fetchImpl || defaultImpl;
    const result = impl(reqUrl, init || {});
    return Promise.resolve(result);
  };

  FakeWebSocket.instances = [];
  global.WebSocket = FakeWebSocket;
  // Reset these class-level (static) knobs every load -- FakeMediaRecorder
  // itself is defined once for the whole harness module (not re-required
  // per test), so a setting left on by one test would otherwise leak into
  // the next one.
  FakeMediaRecorder.asyncStop = false;
  FakeMediaRecorder.asyncStopDelayMs = 0;
  FakeMediaRecorder.finalChunkSize = 1000;
  FakeMediaRecorder.throwOnConstruct = false;
  FakeMediaRecorder.throwOnConstructMessage = "simulated capture failure";
  global.MediaRecorder = FakeMediaRecorder;
  global.MediaStream = win.MediaStream || function MediaStream() {};

  delete require.cache[require.resolve(APP_JS_PATH)];
  const app = require(APP_JS_PATH);
  return { app, win, fetchCalls, FakeWebSocket, FakeMediaRecorder };
}

let passed = 0;
let failed = 0;
const failures = [];
// `test()` only REGISTERS a test; it does not run it yet (see `report()`
// below). This matters because loadApp() mutates process-wide globals
// (global.fetch, global.document, ...) -- running tests concurrently (as
// firing every test()'s async body immediately, uncoordinated, would do)
// lets a later test's loadApp() call clobber an earlier test's globals
// while that earlier test is still awaiting something, corrupting both.
// report() runs the registered tests one at a time, each fully finishing
// (including every microtask inside it) before the next one's loadApp()
// touches the shared globals again.
const registered = [];

function test(name, fn) {
  registered.push({ name, fn });
}

async function report() {
  for (const { name, fn } of registered) {
    try {
      await fn();
      passed++;
      console.log(`PASS - ${name}`);
    } catch (err) {
      failed++;
      failures.push(name);
      console.log(`FAIL - ${name}`);
      console.log("   ", err && err.stack ? err.stack : err);
    }
  }
  console.log(`\n${passed} passed, ${failed} failed`);
  if (failed) {
    console.log("Failed:", failures.join(", "));
  }
  process.exitCode = failed ? 1 : 0;
}

module.exports = { loadApp, test, report };
