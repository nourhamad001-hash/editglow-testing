// Live Filming Assistant -- frontend logic.
// No build step: plain DOM + fetch + WebSocket + MediaRecorder.
//
// Sampling/timing constants come from the backend (GET /api/client-config)
// rather than being hardcoded here, so changing an env var on the server
// changes client behaviour without touching this file.
//
// Attempt isolation: every frame/audio_chunk/clip-upload message is tagged
// with (step_index, attempt_id). The backend assigns a fresh attempt_id
// each time recording starts (see the "attempt_started" message) and again
// on retry/advance; anything tagged with a stale pair is dropped
// server-side, so a race during a retry can never apply old analysis to a
// new attempt.

const el = (id) => document.getElementById(id);
function showCountdownDigit(digit) {
  const overlay = el("countdown-overlay");
  overlay.textContent = digit || "";
  overlay.classList.toggle("hidden", !digit);
}

// Access-token passthrough (see ACCESS_TOKEN in .env.example). If the page
// was opened with ?token=..., remember it (so it survives this session even
// if the URL is later shared/bookmarked without the query string) and send
// it with every API/WS call. A no-op when the server has no ACCESS_TOKEN
// configured -- the server simply ignores the header/param in that case.
const ACCESS_TOKEN = (() => {
  const fromUrl = new URLSearchParams(location.hash.slice(1)).get("token") ||
    new URLSearchParams(location.search).get("token");
  if (fromUrl) {
    try { sessionStorage.setItem("filming_assistant_token", fromUrl); } catch (e) { /* ignore */ }
    return fromUrl;
  }
  try { return sessionStorage.getItem("filming_assistant_token") || ""; } catch (e) { return ""; }
})();

const GUIDED_BASE = location.pathname.startsWith("/guided-shoot/") ? "/guided-shoot" : "";
function apiFetch(url, opts = {}) {
  if (url.startsWith("/api/")) url = GUIDED_BASE + url;
  const headers = Object.assign({}, opts.headers || {});
  if (ACCESS_TOKEN) headers["X-Access-Token"] = ACCESS_TOKEN;
  return fetch(url, Object.assign({}, opts, { headers }));
}

const state = {
  sessionId: null,
  plan: [],
  currentStepIndex: 0,
  currentAttemptId: null,
  ws: null,
  stream: null,

  clientConfig: {
    frame_sample_interval_ms: 900,
    frame_min_interval_ms: 100,
    audio_chunk_ms: 4000,
    audio_overlap_ms: 1000,
  },

  // Adaptive frame sampling: starts at the configured baseline and eases
  // down toward frame_min_interval_ms only while the device demonstrably
  // keeps up (capture+encode time well under the interval); eases back up
  // otherwise. Never guessed outright at ~10fps regardless of hardware.
  frameIntervalMs: 900,
  frameSamplingActive: false,
  frameSamplingGeneration: 0,
  frameSamplingTimer: null,

  videoRecorder: null,
  captureStop: null,
  saveStage: "idle",
  saveTimeouts: { capture: 12000, upload: 180000, request: 20000 },
  videoMimeType: null,
  videoChunks: [],
  recording: false,
  lastUploadAttemptFailed: false,

  audioSamplers: [],   // {stopped, activeRecorder}
  canvas: el("sampler-canvas"),

  // Per-attempt guards against duplicate actions.
  autoActionAttemptHandled: null,
  stepCompletedLocally: false,
  retryRequired: false,
  firstVoiceWaiting: false,
  firstVoiceWaitError: "",
  firstVoicePlayedKey: null,
  rejectedTake: null,
  finishingRejectedTake: null,

  // Phase 4: the correlated start handshake. startRecording() generates a
  // fresh, unique start_request_id, sends it to the backend, and waits for
  // an "attempt_started" reply that echoes the EXACT SAME id back before
  // starting either the video recorder or the audio samplers (together --
  // see beginCaptureNow). `pendingStartRequestId` is the single source of
  // truth for "is a start request outstanding, and which one": a reply is
  // honored only if it matches this value exactly (and the step it was for)
  // -- see handleWsMessage's "attempt_started" case and
  // invalidatePendingStart(). null whenever no start request is in flight.
  pendingStartRequestId: null,
  pendingStartTimeoutHandle: null,
  startRequestSeq: 0,

  // Phase 4: caches the (step_index, attempt_id) pair a clip has been
  // CONFIRMED successfully uploaded for (a definite "yes" response from the
  // server, not merely "no exception was thrown"). stopRecordingAndUpload
  // ThenComplete checks this before re-uploading on a retry, so retrying a
  // failed /step/complete after a successful upload never resends the
  // video. Cleared only when a genuinely new recording attempt begins (see
  // beginCaptureNow, the retry-step handler, and goToNextStepOrFinish) --
  // never merely on a failed completion retry.
  savedClip: null,

  // Fix #3: guards goToNextStepOrFinish against a concurrent/duplicate
  // advance request the same way `isUploading` (declared above) guards
  // stopRecordingAndUploadThenComplete.
  advancing: false,

  // Phase 6: session recovery. Set once a recovered session's GET
  // /api/session/{id} response has loaded successfully (see
  // attemptSessionRecovery) -- "Continue filming" reads current_step_index
  // from here rather than assuming 0, so resuming lands on the step the
  // session was actually on, not the start.
  recoveredSessionData: null,
  guidanceLanguage: "en-US",
};


// Local-only timing: no video, transcript, credentials or review text is logged.
function saveTimingStart() {
  const identity = `${state.sessionId}:${state.currentStepIndex}:${state.currentAttemptId}`;
  if (!state.saveTiming || state.saveTiming.identity !== identity) {
    state.saveTiming = {identity, bytes: null, durationMs: null, captureMs: null,
      workflowMs: null, feedbackWaitMs: 0, requests: [], outcome: "Preparing save"};
  }
  saveTimingRender();
  return state.saveTiming;
}
function saveTimingRender() {
  const trace = state.saveTiming;
  if (!trace) return;
  let panel = el("save-timing-panel");
  if (!panel) {
    const anchor = el("recording-handshake-status");
    if (!anchor) return;
    panel = document.createElement("details"); panel.id = "save-timing-panel";
    panel.className = "card";
    const title = document.createElement("summary"); title.textContent = "Save timing";
    const output = document.createElement("textarea"); output.id = "save-timing-output";
    output.readOnly = true; output.rows = 11; output.style.width = "100%";
    output.setAttribute("aria-label", "Save timing diagnostics");
    panel.append(title, output); anchor.after(panel);
  }
  const secs = n => n == null ? "not measured" : `${(n / 1000).toFixed(2)} s`;
  const lines = ["Save timing (this device)", `Result: ${trace.outcome}`,
    `Recording duration: ${secs(trace.durationMs)}`,
    `Clip size: ${trace.bytes == null ? "not measured" : (trace.bytes / 1000000).toFixed(2) + " MB"}`,
    `Finishing capture: ${secs(trace.captureMs)}`,
    `Save workflow including feedback: ${secs(trace.workflowMs)}`,
    `Remaining feedback wait after saving: ${secs(trace.feedbackWaitMs)}`];
  for (const req of trace.requests) {
    lines.push(`${req.label}: ${req.ms == null ? "pending" : secs(req.ms)}; ${req.outcome}`);
    if (req.headersMs != null) lines.push(`  Until response headers: ${secs(req.headersMs)}; response body: ${secs(req.bodyMs)}`);
  }
  lines.push("Upload time includes transfer + server processing + response.",
    "No audio/video content or account details are included.");
  const finalScreen = el("screen-final");
  if (finalScreen?.classList.contains("active")) finalScreen.append(panel);
  else el("recording-handshake-status")?.after(panel);
  el("save-timing-output").value = lines.join("\n");
}
async function saveTimingFeedback(feedback) {
  const trace = state.saveTiming, started = performance.now();
  try { return await feedback; }
  finally {
    if (trace) { trace.feedbackWaitMs += performance.now() - started; saveTimingRender(); }
  }
}

// Presentation only: blur is CSS on the preview, never on sampled/exported frames.
// Bounded local diagnostics: no token, URL, audio, frame or transcript content.
const startDebugRows = [];
const startDebugTimes = new Map();
function traceStart(event, requestId = null, fields = {}) {
  try {
    const now = performance.now();
    const row = {time: new Date().toISOString(), event, request: requestId,
      elapsed_ms: startDebugTimes.has(requestId) ? Math.round(now - startDebugTimes.get(requestId)) : null,
      socket: state.ws?.readyState ?? -1, queued_bytes: state.ws?.bufferedAmount ?? 0,
      hidden: !!document.hidden, ...fields};
    startDebugRows.push(row); if (startDebugRows.length > 60) startDebugRows.shift();
    let panel = el("start-debug-panel");
    if (!panel) {
      panel = document.createElement("details"); panel.id = "start-debug-panel"; panel.className = "card";
      const summary = document.createElement("summary"); summary.textContent = "Recording connection debug";
      const out = document.createElement("textarea"); out.id = "start-debug-output"; out.readOnly = true;
      out.rows = 10; out.style.width = "100%"; out.setAttribute("aria-label", "Recording connection diagnostics");
      panel.append(summary, out); el("recording-handshake-status")?.after(panel);
    }
    el("start-debug-output").value = startDebugRows.map(row => JSON.stringify(row)).join("\n");
  } catch (_) { /* Diagnostics must never interrupt recording. */ }
}

function renderCaptureOverlay() {
  const preview = el("preview"), camera = el("camera-box");
  if (!preview || !camera) return;
  const host = preview.closest(".camera-preview") || preview.parentElement;
  let overlay = el("capture-state-overlay");
  if (!overlay) {
    overlay = document.createElement("section");
    overlay.id = "capture-state-overlay"; overlay.className = "capture-state-overlay";
    overlay.hidden = true;
    overlay.setAttribute("aria-label", "Filming status");
    overlay.innerHTML = '<div class="capture-state-card"><span class="capture-state-spinner" aria-hidden="true"></span><div class="capture-state-copy" role="status" aria-live="polite" aria-atomic="true"><h3 id="capture-state-title"></h3><p id="capture-state-message" dir="auto"></p></div><button id="capture-state-action" class="capture-state-action" type="button"></button></div>';
    host.append(overlay);
    el("capture-state-action").addEventListener("click", captureOverlayAction);
  }
  let mode = "", title = "", message = "", action = "";
  const visible = !!state.stream && !state.recording && el("screen-film")?.classList.contains("active");
  if (visible) {
    if (state.firstVoiceWaiting) {
      mode = "first-voice-wait";
      title = state.firstVoiceWaitError ? "Voice guide paused" : "Getting your first shot ready…";
      message = state.firstVoiceWaitError || "";
      if (state.firstVoiceWaitError) action = "Resume voice guide";
    } else if (state.finishingRejectedTake) {
      mode = "saving"; title = "Stopping this take…"; message = "This take won’t be saved.";
    } else if (state.isUploading) {
      mode = "saving";
      const saved = state.savedClip?.stepIndex === state.currentStepIndex
        && state.savedClip?.attemptId === state.currentAttemptId;
      title = saved ? "Finishing this shot…" : "Saving your clip…";
      message = saved ? "Waiting for confirmation and voice guidance to finish."
        : el("upload-error-text")?.textContent || "Keep this page open while your video saves.";
    } else if (state.overlayActionBusy || state.advancing) {
      mode = "saving"; title = "Getting ready…"; message = "Opening your shot.";
    } else if (state.lastUploadAttemptFailed) {
      mode = "upload-failed"; title = "Couldn’t confirm saving";
      message = "Your take is kept on this page. Tap to try again."; action = "Retry upload";
    } else if (state.retryRequired) {
      mode = "retry"; title = "Let’s try that shot again";
      message = state.overlayActionError || el("shot-result-reason")?.textContent || "Try the shot again when you’re ready.";
      action = "Retry shot";
    }
  }
  overlay.hidden = !mode;
  overlay.dataset.mode = mode;
  overlay.setAttribute("aria-busy", mode === "saving" || (mode === "first-voice-wait" && !state.firstVoiceWaitError) ? "true" : "false");
  camera.classList.toggle("capture-overlay-active", !!mode);
  host.classList.toggle("capture-preview-obscured", !!mode);
  const set = (id, text) => { const node = el(id); if (node.textContent !== text) node.textContent = text; };
  set("capture-state-title", title); set("capture-state-message", message);
  const button = el("capture-state-action");
  button.hidden = !action; button.disabled = !action || !!state.overlayActionBusy;
  if (button.textContent !== action) button.textContent = action;
  overlay.querySelector(".capture-state-spinner").hidden = mode !== "saving" && !(mode === "first-voice-wait" && !state.firstVoiceWaitError);
}

async function captureOverlayAction() {
  if (state.firstVoiceWaiting) {
    if (!state.firstVoiceWaitError) return;
    try { voiceGuide.unlockAudio(); } catch (_) { /* existing permission handling */ }
    voiceGuide.resume(); void guideShot(); return;
  }
  if (state.finishingRejectedTake || state.isUploading || state.advancing || state.overlayActionBusy) return;
  const upload = state.lastUploadAttemptFailed;
  if (!upload && !state.retryRequired) return;
  state.overlayActionBusy = true; state.overlayActionError = "";
  renderCaptureOverlay();
  try {
    if (upload) {
      const saved = await stopRecordingAndUploadThenComplete({manual: true, markComplete: !state.retryRequired});
      if (saved) voiceGuide.status(state.retryRequired
        ? "Take saved. Tap Retry shot when ready."
        : "Take saved. Use Next step to continue.");
    } else {
      try { voiceGuide.unlockAudio(); } catch (_) { /* Voice must not swallow the retry action. */ }
      voiceGuide.cancel(); guidedRetries = 0;
      if (await resetShot()) void guideShot();
      else state.overlayActionError = "Could not restart this shot. Your take is kept. Try again.";
    }
  } finally {
    state.overlayActionBusy = false;
    renderCaptureOverlay();
  }
}

const GUIDANCE = {
  "en-US": {
    numbers: ["five", "four", "three", "two", "one"],
    shot: "In this shot", framing: "Framing", preview: "Follow the preview", done: "Done when",
    start: "Recording starts after the countdown.", retry: "Retry this shot.",
    next: "Complete. Next shot.", complete: "Shot complete.", saving: "I’m saving the video now.", finished: "We finished filming this video.",
  },
  "fr-FR": {
    numbers: ["cinq", "quatre", "trois", "deux", "un"],
    shot: "Pour cette prise", framing: "Cadrage", preview: "Suis l’aperçu", done: "La prise est réussie quand",
    start: "L’enregistrement commence après le compte à rebours.", retry: "Refais cette prise.",
    next: "Prise terminée. Passons à la suivante.", complete: "Prise réussie.", saving: "Ton clip est en cours de sauvegarde.", finished: "Nous avons terminé de filmer cette vidéo.",
  },
  "ar-LB": {
    numbers: ["خمسة", "أربعة", "تلاتة", "تنين", "واحد"],
    shot: "بهاللقطة", framing: "الكادر", preview: "اتّبعي المعاينة", done: "اللقطة بتخلص لمّا",
    start: "التسجيل رح يبلّش بعد العدّ.", retry: "خلّينا نعيد هاللقطة.",
    next: "خلصت اللقطة. منروح عاللقطة اللي بعدها.", complete: "تمام، خلصت هاللقطة.", saving: "عم نحفظ الفيديو هلّق.", finished: "خلّصنا تصوير هالفيديو.",
  },
};

function guidancePhrases() {
  return GUIDANCE[state.guidanceLanguage] || GUIDANCE["en-US"];
}

// Voice automation never replaces the recording/save handshake.
const GuideClass = typeof VoiceGuide !== "undefined" ? VoiceGuide : require("./voice-guide.js");
let guidedRetries = 0;
const voiceGuide = new GuideClass({
  synth: window.speechSynthesis, Utterance: window.SpeechSynthesisUtterance,
  status: text => {
    el("voice-guide-status").textContent = text;
    if (state.firstVoiceWaiting && !voiceGuide.enabled) {
      state.firstVoiceWaitError = text; renderCaptureOverlay();
    }
  },
  playbackStarted: () => {
    if (!state.firstVoiceWaiting) return;
    state.firstVoicePlayedKey = `${state.sessionId}|${state.guidanceLanguage}`;
    state.firstVoiceWaiting = false; state.firstVoiceWaitError = "";
    renderCaptureOverlay();
  },
  countdown: showCountdownDigit,
  language: () => state.guidanceLanguage,
  numbers: () => guidancePhrases().numbers,
  remoteEnabled: () => state.clientConfig.speechify_enabled === true,
  context: () => `${state.sessionId || ""}|${state.guidanceLanguage}`,
  loadAudio: async (text, signal, context) => {
    const sessionId = context.split("|")[0];
    const reply = await apiFetch(`/api/session/${encodeURIComponent(sessionId)}/guidance-audio`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({text}), signal,
    });
    if (!reply.ok) throw new Error("Speechify guidance is unavailable. Check the server or record manually.");
    return reply.arrayBuffer();
  },
  ready: () => !!state.stream && isLiveConnectionReady() && !(state.captureStop && !state.captureStop.finished)
    && !state.recording && !state.isUploading && !state.advancing && !state.pendingStartRequestId,
  start: () => startRecording(),
});
function shotVoiceText(step) {
  const phrases = guidancePhrases();
  return `${phrases.shot}: ${step.instructions}. ${phrases.framing}: ${step.framing || phrases.preview}. ${phrases.done}: ${step.completion_criteria}. ${phrases.start}`;
}
function preparePlanVoices() {
  const current = state.plan[state.currentStepIndex];
  if (!state.sessionId || !current) return Promise.resolve([]);
  const phrases = guidancePhrases();
  // Only the current instructions plus shared phrases are warmed at startup.
  // The current step is urgent; future steps must not queue ahead of it.
  return voiceGuide.prepare([...new Set([
    shotVoiceText(current), ...phrases.numbers,
    phrases.complete, phrases.retry, phrases.saving, phrases.next, phrases.finished,
  ].filter(Boolean))], true);
}
function prepareNextShotVoice() {
  if (!state.recording || !state.sessionId) return;
  const next = state.plan[state.currentStepIndex + 1];
  if (next) void voiceGuide.prepare([shotVoiceText(next)]);
}
function guideShot(prefix = "") {
  if (state.closeSaving) return;
  const step = state.plan[state.currentStepIndex];
  if (!step) return Promise.resolve(false);
  if (voiceGuide.enabled && state.currentStepIndex === 0
      && state.firstVoicePlayedKey !== `${state.sessionId}|${state.guidanceLanguage}`) {
    state.firstVoiceWaiting = true; state.firstVoiceWaitError = "";
    renderCaptureOverlay();
  }
  return voiceGuide.run([prefix, shotVoiceText(step)].filter(Boolean),
    `${state.sessionId}:${state.currentStepIndex}`);
}
el("voice-pause-btn").addEventListener("click", () => {
  voiceGuide.pause("Automatic starts paused. Current recording, if any, continues. Use Stop recording to stop it.");
  state.firstVoiceWaiting = false; state.firstVoiceWaitError = ""; renderCaptureOverlay();
  if (state.pendingStartRequestId) cancelPendingRecordingStart();
});
el("voice-resume-btn").addEventListener("click", async () => {
  voiceGuide.unlockAudio();
  if (state.recording || state.isUploading || state.advancing) return;
  if (hasUnconfirmedTake()) {
    showUploadError("This take is not confirmed saved. Use Retry upload before resuming automatic recording.");
    return;
  }
  voiceGuide.resume(); guidedRetries = 0;
  if (!state.stream) { await enableCamera(); return; }
  if (state.retryRequired && !(await resetShot())) { voiceGuide.pause("Retry reset failed."); return; }
  if (state.stepCompletedLocally) { await goToNextStepOrFinish(); return; }
  void guideShot();
});
window.addEventListener("pagehide", () => voiceGuide.pause("Page closed."));
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    voiceGuide.pause("Page hidden. Return here and Resume voice guide.");
    traceStart("page_hidden", state.pendingStartRequestId);
    if (state.pendingStartRequestId) cancelPendingRecordingStart();
  }
});

// How long to wait for the backend's "attempt_started" reply before
// treating a recording-start request as failed (visibly) rather than
// leaving the user staring at "Preparing recording…" forever.
const START_ACK_TIMEOUT_MS = 4000;

function showScreen(id) {
  document.querySelectorAll(".screen").forEach((s) => s.classList.remove("active"));
  el(id).classList.add("active");
  renderCaptureOverlay();
  if (state.saveTiming) saveTimingRender();
}

// ---------------------------------------------------------------------
// Client config
// ---------------------------------------------------------------------

async function loadClientConfig() {
  try {
    const resp = await apiFetch("/api/client-config");
    if (resp.ok) {
      const incoming = await resp.json();
      if (!incoming || typeof incoming !== "object" || Array.isArray(incoming)) throw new Error("Invalid server settings");
      const merged = {...state.clientConfig,...incoming};
      for (const [name,min,max] of [["frame_sample_interval_ms",100,10000],["frame_min_interval_ms",50,10000],
        ["audio_chunk_ms",1000,30000],["audio_overlap_ms",0,10000]]) {
        if (!Number.isFinite(merged[name]) || merged[name] < min || merged[name] > max) merged[name] = state.clientConfig[name];
      }
      merged.frame_min_interval_ms = Math.min(merged.frame_min_interval_ms,merged.frame_sample_interval_ms);
      merged.speechify_enabled = merged.speechify_enabled === true;
      state.clientConfig = merged;
      state.clientConfigLoaded = true;
      state.frameIntervalMs = state.clientConfig.frame_sample_interval_ms;
      preparePlanVoices();
    }
  } catch (err) {
    // Fall back to the built-in defaults already in state.clientConfig;
    // not fatal, just less finely tuned to this server's configuration.
  }
}
const clientConfigReady = loadClientConfig();

// ---------------------------------------------------------------------
// Screen 1: topic -> plan
// ---------------------------------------------------------------------

el("topic-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (state.creatingPlan) return;
  const topic = el("topic-input").value.trim();
  if (!topic) return;
  state.creatingPlan = true;
  const fields = [...el("topic-form").querySelectorAll("input, select, button")];
  const disabledBefore = fields.map(field => field.disabled);
  fields.forEach(field => { field.disabled = true; });
  voiceGuide.unlockAudio();
  const language = el("guidance-language").value;
  el("topic-status").textContent = "Generating your filming plan…";
  try {
    await clientConfigReady;
    if (!state.clientConfigLoaded) throw new Error("Could not load server settings. Reload the page and try again.");
    let data;
    if (state.pendingPlan?.topic === topic && state.pendingPlan.language === language) {
      data = state.pendingPlan.data;
    } else {
      const resp = await apiFetch("/api/session", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({topic, guidance_language: language}),
      });
      if (!resp.ok) throw new Error(`server returned ${resp.status}`);
      data = await resp.json();
      state.pendingPlan = {topic, language, data};
    }
    state.sessionId = data.session_id;
    state.plan = data.plan;
    state.guidanceLanguage = data.guidance_language || "en-US";
    state.currentStepIndex = 0;
    // Prepare the current shot without waiting for the whole plan's audio.
    void preparePlanVoices();
    renderPlan(data);
    connectWebSocket();
    rememberSessionInUrl(data.session_id);
    renderStep(); showScreen("screen-film");
    state.pendingPlan = null;
    el("topic-status").textContent = "";
    if (typeof cameraAccessMessage === "function") cameraAccessMessage("Tap Enable camera & microphone to start this shoot.");
  } catch (err) {
    el("topic-status").textContent = "Could not finish your filming plan: " + err.message + " Try again.";
  } finally {
    state.creatingPlan = false;
    fields.forEach((field, index) => { field.disabled = disabledBefore[index]; });
  }
});

/** Puts `?session=<id>` on the address bar (preserving an existing
 * `?token=`, and without adding a new history entry) so that reloading this
 * same tab, or sharing/bookmarking the URL, becomes a recovery link for
 * this session -- see attemptSessionRecovery below. Best-effort: a failure
 * here (e.g. a browser that disallows history.replaceState in some
 * embedded context) only means the convenience link doesn't update; it
 * never affects the live session itself. */
function rememberSessionInUrl(sessionId) {
  try {
    const url = new URL(location.href);
    url.searchParams.set("session", sessionId);
    history.replaceState(null, "", url.toString());
  } catch (e) { /* non-fatal */ }
}

function renderPlan(data) {
  el("plan-mock-banner").classList.toggle("hidden", !data.plan_mocked);
  if (data.plan_mocked) {
    el("plan-mock-banner").textContent = data.plan_error
      ? `Using a mock plan (Claude call failed: ${data.plan_error}).`
      : "Using a mock plan (no Claude API key configured on the server).";
  }
  const list = el("plan-list");
  list.innerHTML = "";
  data.plan.forEach((step) => {
    const li = document.createElement("li");
    li.innerHTML = `<strong>${escapeHtml(step.title)}</strong><br>${escapeHtml(step.instructions)}<br><span class="crit">Done when: ${escapeHtml(step.completion_criteria)}</span>`;
    list.appendChild(li);
  });
}

el("start-filming-btn").addEventListener("click", () => {
  voiceGuide.unlockAudio();
  state.currentStepIndex = 0;
  renderStep();
  showScreen("screen-film");
});

// ---------------------------------------------------------------------
// WebSocket
// ---------------------------------------------------------------------

function connectionTrace(...args) { if (typeof traceStart === "function") traceStart(...args); }
// Connection ownership prevents old sockets/timers from affecting a newer session.
let socketGeneration = 0, reconnectTimer = null, heartbeatTimer = null, socketOpenTimer = null;
let reconnectAttempts = 0, connectionStopped = false;
function isLiveConnectionReady() {
  return state.ws?.readyState === WebSocket.OPEN && state.ws.__editglowVerified !== false;
}
function connectionNotice(text, retry = false) {
  let box = el("connection-status");
  if (!box) {
    box = document.createElement("div"); box.id = "connection-status"; box.className = "card";
    const label = document.createElement("span"); label.id = "connection-status-text";
    label.setAttribute("role", "status"); label.setAttribute("aria-live", "polite");
    const button = document.createElement("button"); button.id = "connection-retry-btn";
    button.type = "button"; button.className = "secondary"; button.textContent = "Reconnect";
    button.addEventListener("click", () => { if (state.ws?.readyState !== WebSocket.CONNECTING) connectWebSocket(); });
    box.append(label, button); el("voice-guide-status")?.before(box);
  }
  el("connection-status-text").textContent = text;
  el("connection-retry-btn").hidden = !retry;
}
function stopConnection() {
  connectionStopped = true; ++socketGeneration;
  clearTimeout(reconnectTimer); clearInterval(heartbeatTimer); clearTimeout(socketOpenTimer);
  reconnectTimer = heartbeatTimer = socketOpenTimer = null;
  try { state.ws?.close(); } catch (_) { /* already closed */ }
}
function connectWebSocket() {
  stopConnection(); connectionStopped = false; reconnectAttempts = 0;
  openConnection(state.sessionId, false);
}
function openConnection(sessionId, recovering) {
  if (connectionStopped || state.sessionId !== sessionId) return;
  const generation = ++socketGeneration;
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const tokenQs = ACCESS_TOKEN ? `?token=${encodeURIComponent(ACCESS_TOKEN)}` : "";
  const ws = new WebSocket(`${proto}://${location.host}${GUIDED_BASE}/ws/session/${encodeURIComponent(sessionId)}${tokenQs}`);
  ws.__editglowVerified = false; state.ws = ws;
  let lastPong = performance.now(), failed = false;
  const current = () => generation === socketGeneration && !connectionStopped && state.sessionId === sessionId;
  ws.__editglowWake = () => {
    if (!current() || ws.readyState !== WebSocket.OPEN) return;
    lastPong = performance.now();
    try { ws.send(JSON.stringify({type:"ping"})); } catch (_) { /* normal error/close recovery handles it */ }
  };
  const schedule = code => {
    if (!current() || reconnectTimer !== null) return;
    if ([1008,4401,4403,4404].includes(code)) {
      connectionStopped = true;
      connectionNotice(code === 4404 ? "This filming session is unavailable. Keep any unsaved clip before leaving." : "Connection requires sign-in or permission. Keep any unsaved clip before leaving.", true);
      return;
    }
    if (reconnectAttempts >= 6) { connectionNotice("Connection unavailable. Check the server and tunnel, then Reconnect.", true); return; }
    const delay = [1000,2000,4000,8000,12000,20000][reconnectAttempts++];
    connectionNotice("Reconnecting… Your current take stays on this page.", true);
    reconnectTimer = setTimeout(() => { reconnectTimer = null; openConnection(sessionId, true); }, delay);
  };
  const lost = (code, clean) => {
    if (!current() || failed) return;
    failed = true; clearInterval(heartbeatTimer); clearTimeout(socketOpenTimer);
    connectionTrace("socket_closed", state.pendingStartRequestId, {code:code ?? null, clean:!!clean});
    voiceGuide.pause("Connection lost. Reconnecting…");
    abandonPendingStartOnDisconnect();
    if (state.recording || (state.captureStop && !state.captureStop.finished)) {
      stopRecordingCapture().catch(() => {}).finally(() => {
        if (!current()) return;
        setStepWorkflowControlsBusy(false);
        setReviewStatus("Recording stopped when the connection was lost. Your take is kept on this page. Save it or retry the shot after reconnecting.");
      });
    }
    setReviewStatus("Connection lost. Reconnecting…");
    schedule(code);
  };
  connectionNotice(recovering ? "Reconnecting…" : "Connecting…");
  socketOpenTimer = setTimeout(() => { if (current() && ws.readyState !== WebSocket.OPEN) { lost(1006, false); try { ws.close(); } catch (_) {} } }, 12000);
  ws.onopen = async () => {
    if (!current()) return;
    clearTimeout(socketOpenTimer); connectionTrace("socket_open");
    try {
      if (recovering) {
        const response = await saveFetch(`/api/session/${encodeURIComponent(sessionId)}`, {method:"GET",cache:"no-store"}, 12000);
        if (!current() || ws.readyState !== WebSocket.OPEN) return;
        if (!response.ok) { lost(response.status === 401 ? 4401 : response.status === 404 ? 4404 : 1006, false); ws.close(); return; }
        const data = await response.json();
        if (data.current_step_index !== state.currentStepIndex
            || (state.currentAttemptId !== null && data.current_attempt_id !== state.currentAttemptId)) {
          connectionNotice("The session changed on the server. Keep your current take before reopening this session.", true);
          return;
        }
      }
      if (!current() || failed || ws.readyState !== WebSocket.OPEN) return;
      ws.__editglowVerified = true; reconnectAttempts = 0; lastPong = performance.now();
      connectionNotice("Connected"); setReviewStatus("Connected. Tap Resume voice guide when ready.");
      heartbeatTimer = setInterval(() => {
        if (!current() || document.hidden) { lastPong = performance.now(); return; }
        if (performance.now() - lastPong > 35000) { lost(1006, false); try { ws.close(); } catch (_) {} return; }
        try { ws.send(JSON.stringify({type:"ping"})); } catch (_) { lost(1006, false); }
      }, 10000);
    } catch (_) { if (current()) { lost(1006, false); try { ws.close(); } catch (_) {} } }
  };
  ws.onmessage = event => {
    if (!current() || failed) return;
    let msg; try { msg = JSON.parse(event.data); } catch (_) { return; }
    if (msg?.type === "pong") { lastPong = performance.now(); return; }
    if (!msg || typeof msg !== "object") return;
    // Until a reopened session is checked, no late analysis may trigger actions.
    if (recovering && !ws.__editglowVerified) return;
    handleWsMessage(msg);
  };
  ws.onclose = event => lost(event?.code, event?.wasClean);
  ws.onerror = () => { if (current()) { connectionTrace("socket_error", state.pendingStartRequestId); lost(1006,false); try { ws.close(); } catch (_) {} } };
}
window.addEventListener("pagehide", stopConnection);

document.addEventListener("visibilitychange", () => {
  if (!document.hidden) state.ws?.__editglowWake?.();
});

/** Invalidates an outstanding start-recording request and, if one was
 * pending, makes that visible and leaves "Start recording" retryable --
 * covers the "disconnect" case in the correlated start handshake. A no-op
 * if nothing was pending. */
function abandonPendingStartOnDisconnect() {
  if (state.pendingStartRequestId === null) return;
  invalidatePendingStart();
  setRecordingHandshakeStatus("Connection lost before the recording could start -- tap Start recording to try again.");
  el("record-toggle-btn").textContent = "Start recording";
  el("record-toggle-btn").disabled = false;
}

function wsSend(obj) {
  const tracked = obj.type === "recording_state" || obj.type === "capture_started" || obj.type === "capture_failed";
  if (tracked) traceStart("send_" + obj.type, obj.start_request_id ?? null,
    {active: obj.active ?? null, sent: !!state.ws && state.ws.readyState === WebSocket.OPEN});
  if (state.ws && state.ws.readyState === WebSocket.OPEN) {
    try { state.ws.send(JSON.stringify(obj)); return true; }
    catch (_) { connectionNotice("Connection interrupted. Reconnect before starting.", true); return false; }
  }
}

/** True if a message tagged with (step_index, attempt_id) still applies to
 * what's on screen right now. A message with attempt_id === null is a
 * pre-recording PREVIEW message (requirement #6) and is always considered
 * current -- it isn't part of the attempt-isolated pipeline at all. This is
 * the frontend half of attempt isolation (requirement #3): even though the
 * backend already drops/re-checks stale results before emitting them, the
 * frontend re-checks again on receipt, since messages can still be queued
 * in flight (e.g. in the websocket's own buffer) at the moment the user
 * retries or advances locally. */
function isCurrentMessage(msg) {
  if (msg.attempt_id === null || msg.attempt_id === undefined) return true; // preview
  return msg.step_index === state.currentStepIndex && msg.attempt_id === state.currentAttemptId;
}

function handleWsMessage(msg) {
  switch (msg.type) {
    case "connected":
      break;
    case "attempt_started":
      traceStart("ack_received", msg.start_request_id, {accepted: state.pendingStartRequestId !== null
        && msg.start_request_id === state.pendingStartRequestId && msg.step_index === state.currentStepIndex});
      // Phase 4 correlated start handshake: honor this reply ONLY if it
      // echoes the exact start_request_id this client is currently waiting
      // on, for the exact step it was sent for. This is what a bare
      // step_index/recording-flag check could not guarantee -- a delayed
      // reply to an EARLIER recording-start request on the very same step
      // (e.g. Stop, then Start again before the first reply arrives) would
      // pass a step_index check but carries a stale attempt_id; the unique
      // per-request id catches that case specifically. Anything that
      // doesn't match -- stale, duplicate, for a cancelled request, or for
      // a step the user has since left -- is ignored completely: it must
      // never change currentAttemptId or start any recorder.
      if (
        state.pendingStartRequestId === null ||
        msg.start_request_id === undefined ||
        msg.start_request_id !== state.pendingStartRequestId ||
        msg.step_index !== state.currentStepIndex
      ) {
        break;
      }
      invalidatePendingStart();  // this request is now resolved; stop waiting on it
      state.currentAttemptId = msg.attempt_id;
      state.autoActionAttemptHandled = null;
      state.savedClip = null;  // a brand-new attempt -- any cached result was for a different one
      beginCaptureNow(msg.step_index, msg.attempt_id, msg.start_request_id);
      break;
    case "recording_prepare_expired":
      // The backend's own server-side backstop (see _prepare_expiry_loop)
      // expired a preparation that sat unconfirmed too long -- normally
      // this client's own (shorter) START_ACK_TIMEOUT_MS already resolved
      // it first, so pendingStartRequestId is usually already null by the
      // time this arrives. Handled anyway for the rare case it isn't
      // (e.g. an unusually slow tab), so the user is never left staring at
      // "Preparing recording…" indefinitely.
      if (
        state.pendingStartRequestId !== null &&
        msg.start_request_id === state.pendingStartRequestId &&
        msg.step_index === state.currentStepIndex
      ) {
        invalidatePendingStart();
        setRecordingHandshakeStatus(
          "The server gave up waiting for this recording to start -- tap Start recording to try again.",
        );
        el("record-toggle-btn").textContent = "Start recording";
        el("record-toggle-btn").disabled = false;
      }
      break;
    case "quality":
      if (isCurrentMessage(msg)) renderQuality(msg);
      break;
    case "transcript":
      if (isCurrentMessage(msg)) appendTranscript(msg);
      break;
    case "transcript_status":
      if (!isCurrentMessage(msg)) break;
      el("transcript-status").textContent = msg.available === false
        ? `Transcription unavailable: ${msg.detail}`
        : (msg.silence ? "…(listening, no speech detected recently)" : "");
      break;
    case "review_status":
      if (isCurrentMessage(msg)) renderReviewStatus(msg);
      break;
    case "review":
      if (isCurrentMessage(msg)) renderReview(msg);
      break;
    case "auto_action":
      handleAutoAction(msg);
      break;
    default:
      break;
  }
}

// ---------------------------------------------------------------------
// Step rendering
// ---------------------------------------------------------------------

function renderStep() {
  state.overlayActionError = "";
  voiceGuide.cancel();
  preparePlanVoices();
  state.retryRequired = false;
  const step = state.plan[state.currentStepIndex];
  el("step-counter").textContent = `Step ${state.currentStepIndex + 1} of ${state.plan.length}`;
  el("step-title").textContent = step.title;
  el("shot-mode").textContent = step.evaluation_mode === "visual"
    ? "Silent action: show the requested action; speaking is not required."
    : "Say the idea in your own words, then pause. Silence alone will not end the shot.";
  el("shot-result").classList.add("hidden");

  el("step-instructions").textContent = step.instructions;
  el("consent-box").classList.toggle("hidden", !!state.stream);
  el("camera-box").classList.toggle("hidden", !state.stream);
  el("transcript-box").textContent = "";
  el("review-panel").classList.add("hidden");
  el("auto-complete-toast").classList.add("hidden");
  hideUploadError();
  el("complete-step-btn").disabled = true;
  el("next-step-btn").disabled = true;
  el("record-toggle-btn").textContent = "Start recording";
  el("record-toggle-btn").disabled = false;
  el("request-review-btn").disabled = true;
  setRecordingHandshakeStatus("");
  state.stepCompletedLocally = false;
}

// ---------------------------------------------------------------------
// Camera / mic
// ---------------------------------------------------------------------

// Camera access is requested only by an explicit camera/resume tap.
// A pending permission sheet must not make this button silently stop working.
const CAMERA_ACCESS_TIMEOUT_MS = 15000;
const CAMERA_PREVIEW_TIMEOUT_MS = 8000;
let cameraOpening = null;
let cameraAccessGeneration = 0;

function cameraAccessMessage(text) {
  const status = el("camera-access-status");
  if (!status) return;
  status.textContent = text;
  status.classList.toggle("hidden", !text);
}

function stopCameraTracks(stream) {
  try { stream?.getTracks().forEach(track => track.stop()); } catch (_) { /* Already released. */ }
}

function cameraAccessError(error, stage) {
  if (stage === "preview" && error?.name === "NotAllowedError") {
    return "Camera access was granted, but preview playback was blocked. Tap Enable camera & microphone again.";
  }
  switch (error?.name) {
    case "NotAllowedError":
    case "PermissionDeniedError":
      return "Camera or microphone access is blocked. Allow both for Expo Go in iPhone Settings, then try again.";
    case "NotFoundError":
    case "DevicesNotFoundError":
      return "No camera or microphone was found on this device.";
    case "NotReadableError":
    case "TrackStartError":
      return "The camera or microphone is busy. Close other camera apps, then try again.";
    case "CameraTimeoutError":
      return "The camera permission request did not finish. Respond to any Allow prompt, then tap Enable camera & microphone to try again.";
    case "PreviewTimeoutError":
      return "Camera access was granted, but the preview did not start. Tap Enable camera & microphone to try again.";
    default:
      return error?.message || "Could not start the camera. Please try again.";
  }
}

function cameraDeadline(promise, timeout, name, run) {
  let timer;
  const expiry = new Promise((_, reject) => {
    timer = setTimeout(() => {
      const error = new Error("Camera startup timed out.");
      error.name = name;
      reject(error);
    }, timeout);
  });
  return Promise.race([promise, expiry, run.cancelledPromise]).finally(() => clearTimeout(timer));
}

function cancelCameraOpening() {
  const run = cameraOpening;
  cameraOpening = null;
  ++cameraAccessGeneration;
  if (run) {
    run.cancel();
    if (run.recordButton) run.recordButton.disabled = run.recordWasDisabled;
  }
  const button = el("consent-enable-btn");
  if (button) {
    button.disabled = false;
    button.textContent = "Enable camera & microphone";
  }
}

function enableCamera() {
  if (state.closeSaving) return Promise.resolve();
  if (cameraOpening) return cameraOpening.promise;
  const run = {generation: ++cameraAccessGeneration, stream: null, cancelled: false};
  run.cancelledPromise = new Promise((_, reject) => {
    run.cancel = () => {
      run.cancelled = true;
      const error = new Error("Camera request cancelled.");
      error.name = "AbortError";
      reject(error);
    };
  });
  // Cancellation may happen just after camera startup has completed.
  run.cancelledPromise.catch(() => {});
  cameraOpening = run;
  const current = () => cameraOpening === run && run.generation === cameraAccessGeneration && !run.cancelled;
  const button = el("consent-enable-btn");
  const recordButton = el("record-toggle-btn");
  const recordWasDisabled = recordButton.disabled;
  run.recordButton = recordButton;
  run.recordWasDisabled = recordWasDisabled;
  recordButton.disabled = true;
  button.disabled = true;
  button.textContent = "Opening camera…";
  cameraAccessMessage("Opening camera and microphone… If asked, tap Allow.");

  run.promise = (async () => {
    try {
      if (!window.isSecureContext) throw new Error("Camera access needs your HTTPS AI Director server address.");
      if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== "function") {
        throw new Error("Camera access is unavailable in this browser view. Reopen this shoot in a supported HTTPS browser or mobile build.");
      }
      const reusable = state.stream && state.stream.getVideoTracks().some(track => track.readyState === "live")
        && state.stream.getAudioTracks().some(track => track.readyState === "live");
      if (!reusable && state.stream) {
        stopCameraTracks(state.stream);
        state.stream = null;
      }
      // Called before any await so iOS receives the request during the tap.
      const request = reusable ? Promise.resolve(state.stream)
        : Promise.resolve(navigator.mediaDevices.getUserMedia({video: {facingMode: "user", width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 24}}, audio: true}));
      request.then(stream => { if (!current()) stopCameraTracks(stream); }, () => {});
      const stream = await cameraDeadline(request, CAMERA_ACCESS_TIMEOUT_MS, "CameraTimeoutError", run);
      if (!current()) { stopCameraTracks(stream); return false; }
      run.stream = stream;
      state.stream = stream;
      const preview = el("preview");
      preview.muted = true;
      preview.autoplay = true;
      preview.playsInline = true;
      preview.setAttribute("playsinline", "");
      preview.srcObject = stream;
      run.stage = "preview";
      el("consent-box").classList.add("hidden");
      el("camera-box").classList.remove("hidden");
      cameraAccessMessage("Starting the live preview…");
      // The video must be visible before requesting playback on iOS.
      // Explicit playback prevents a granted stream from remaining a blank preview.
      await cameraDeadline(Promise.resolve(preview.play()), CAMERA_PREVIEW_TIMEOUT_MS, "PreviewTimeoutError", run);
      if (!current()) { stopCameraTracks(stream); return false; }
      el("consent-box").classList.add("hidden");
      el("camera-box").classList.remove("hidden");
      cameraAccessMessage("");
      if (!state.frameSamplingActive) startFrameSampling();
      voiceGuide.resume();
      try {
        Promise.resolve(guideShot()).catch(error => {
          voiceGuide.pause("Voice guidance could not start. Tap Resume voice guide or record manually.");
        });
      } catch (_) {
        voiceGuide.pause("Voice guidance could not start. Tap Resume voice guide or record manually.");
      }
      return true;
    } catch (error) {
      if (!current()) return false;
      if (run.stream) {
        stopCameraTracks(run.stream);
        if (state.stream === run.stream) state.stream = null;
        if (el("preview").srcObject === run.stream) el("preview").srcObject = null;
      }
      state.frameSamplingActive = false;
      if (state.frameSamplingTimer) clearTimeout(state.frameSamplingTimer);
      state.frameSamplingTimer = null;
      el("consent-box").classList.remove("hidden");
      el("camera-box").classList.add("hidden");
      cameraAccessMessage(cameraAccessError(error, run.stage));
      voiceGuide.pause("Camera is paused. Check the message above and try again.");
      return false;
    } finally {
      if (cameraOpening === run) {
        cameraOpening = null;
        recordButton.disabled = recordWasDisabled;
        button.disabled = false;
        button.textContent = "Enable camera & microphone";
      }
    }
  })();
  return run.promise;
}

el("consent-enable-btn").addEventListener("click", () => {
  try { voiceGuide.unlockAudio(); } catch (_) { /* Audio must not block camera access. */ }
  void enableCamera();
});

/** Release the camera/microphone hardware. Called once filming is fully
 * done (final review screen) so the device's camera indicator turns off
 * and other apps can use it again. */
function releaseMedia() {
  state.firstVoiceWaiting = false; state.firstVoiceWaitError = "";
  cancelCameraOpening();
  voiceGuide.cancel();
  state.frameSamplingActive = false;
  if (state.frameSamplingTimer) {
    clearTimeout(state.frameSamplingTimer);
    state.frameSamplingTimer = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((track) => track.stop());
    state.stream = null;
  }
  const preview = el("preview");
  if (preview) preview.srcObject = null;
  renderCaptureOverlay();
}

function startFrameSampling() {
  const video = el("preview");
  const canvas = state.canvas;
  state.frameSamplingActive = true;
  const samplingGeneration = ++state.frameSamplingGeneration;
  state.frameIntervalMs = state.clientConfig.frame_sample_interval_ms;

  const tick = () => {
    if (!state.frameSamplingActive || samplingGeneration !== state.frameSamplingGeneration) return;
    const tickStart = performance.now();

    const scheduleNext = (processingMs) => {
      if (!state.frameSamplingActive) return;
      // Adaptive rate: ease toward frame_min_interval_ms (configured
      // "~10fps if the device can handle it" ceiling) only when capture +
      // encode is comfortably faster than the current interval; ease back
      // up toward the configured baseline otherwise. Never below
      // frame_min_interval_ms, never above the baseline we started from.
      const baseline = state.clientConfig.frame_sample_interval_ms;
      const floor = state.clientConfig.frame_min_interval_ms;
      if (processingMs < state.frameIntervalMs * 0.4) {
        state.frameIntervalMs = Math.max(floor, state.frameIntervalMs - 50);
      } else if (processingMs > state.frameIntervalMs * 0.8) {
        state.frameIntervalMs = Math.min(baseline, state.frameIntervalMs + 100);
      }
      state.frameSamplingTimer = setTimeout(tick, state.frameIntervalMs);
    };

    if (document.hidden || state.isUploading || state.pendingStartRequestId || !isLiveConnectionReady()
        || (state.ws.bufferedAmount || 0) > 256000 || !video.videoWidth) {
      scheduleNext(0);
      return;
    }
    const identity = {session:state.sessionId,step:state.currentStepIndex,attempt:state.currentAttemptId,recording:state.recording};
    const stillSame = () => state.frameSamplingActive && samplingGeneration === state.frameSamplingGeneration
      && state.sessionId === identity.session && state.currentStepIndex === identity.step
      && state.currentAttemptId === identity.attempt && state.recording === identity.recording;
    canvas.width = 320;
    canvas.height = Math.round(320 * video.videoHeight / video.videoWidth);
    const ctx = canvas.getContext("2d");
    if (!ctx) { scheduleNext(0); return; }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      const processingMs = performance.now() - tickStart;
      if (blob && stillSame()) {
        // Before recording starts (no attempt_id yet), send untagged
        // "preview_frame" messages: cheap local-only lighting/framing
        // feedback, never queued for Claude review and never mixed into
        // the attempt-isolated recording pipeline (requirement #6). Once
        // recording starts, attempt_id is set and every frame switches to
        // the attempt-tagged "frame" message handled by the normal,
        // isolated pipeline -- the two message types/trackers never mix.
        const isRecordingFrame = identity.recording && identity.attempt !== null;
        blobToBase64(blob).then((b64) => {
          if (!stillSame() || !isLiveConnectionReady() || state.pendingStartRequestId || (state.ws.bufferedAmount || 0) > 256000) return;
          if (isRecordingFrame) {
            wsSend({
              type: "frame", ts: Date.now() / 1000,
              step_index: identity.step, attempt_id: identity.attempt,
              data: b64,
            });
          } else {
            wsSend({ type: "preview_frame", ts: Date.now() / 1000, data: b64 });
          }
        });
      }
      scheduleNext(processingMs);
    }, "image/jpeg", 0.6);
  };

  tick();
}

function blobToBase64(blob) {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(reader.result.split(",")[1]);
    reader.readAsDataURL(blob);
  });
}

// ---------------------------------------------------------------------
// Recording: one continuous full-quality clip + two overlapping
// short-segment audio samplers feeding the live transcript/review pipeline.
// Recording (the clip) runs independently of the analysis pipeline, per the
// reliability requirement: a slow/unavailable Claude or whisper backend
// never pauses or corrupts the recorded clip.
// ---------------------------------------------------------------------

el("record-toggle-btn").addEventListener("click", () => {
  voiceGuide.pause("Manual recording control selected.");
  if (state.pendingStartRequestId !== null) {
    cancelPendingRecordingStart();
  } else if (!state.recording) {
    startRecording();
  } else {
    stopRecordingAndUploadThenComplete({ manual: true });
  }
});

function setRecordingHandshakeStatus(text) {
  const node = el("recording-handshake-status");
  if (node) node.textContent = text || "";
  renderCaptureOverlay();
}

/** Clears any outstanding start-recording request, so a late reply to it
 * can never be mistaken for one. Called when the request resolves
 * (matched), and from every place that must invalidate a still-pending one
 * (cancel, Stop, Retry this step, Next step/advance, and a lost
 * connection). */
function invalidatePendingStart() {
  state.pendingStartRequestId = null;
  if (state.pendingStartTimeoutHandle) {
    clearTimeout(state.pendingStartTimeoutHandle);
    state.pendingStartTimeoutHandle = null;
  }
}

/** The user pressed the button while a start request was still pending
 * (its label is "Cancel" in that state -- see the click handler above).
 * Nothing was ever recording, so this just abandons the request and resets
 * the controls; it does not go through stopRecordingCapture() at all. */
function cancelPendingRecordingStart() {
  // Captured BEFORE invalidating: the backend needs these to identify
  // EXACTLY which preparation to cancel (see SessionState.
  // cancel_preparing_recording) -- a bare, untagged cancel would also be
  // accepted, but tagging it means a stale/delayed cancel can never cancel
  // a DIFFERENT, newer preparation that has since superseded this one.
  const stepIndex = state.currentStepIndex;
  const startRequestId = state.pendingStartRequestId;
  invalidatePendingStart();
  setRecordingHandshakeStatus("Recording start cancelled.");
  el("record-toggle-btn").textContent = "Start recording";
  el("record-toggle-btn").disabled = false;
  wsSend({
    type: "recording_state", active: false,
    step_index: stepIndex, start_request_id: startRequestId,
  });
}

/** Sends a correlated recording-start request and waits for the backend to
 * echo its unique start_request_id back in "attempt_started" (handled in
 * handleWsMessage) before anything actually starts capturing -- see
 * beginCaptureNow(). Neither the video recorder nor the audio samplers
 * start here; starting them together, only after a matching
 * acknowledgement, is exactly what fixes "video starts immediately while
 * audio waits" (the previous revision's bug #1) and "a delayed
 * acknowledgement for an abandoned recording on the same step starts
 * sampling with the old attempt id" (bug #2) at the same time -- there is
 * no capture at all for this handler to mis-tag until the handshake has
 * actually completed. */
function startRecording() {
  if (state.closeSaving) return;
  if (state.finishingRejectedTake || isRejectedTake()) {
    setRecordingHandshakeStatus("Tap Retry shot when you’re ready.");
    return;
  }
  if (state.isUploading || state.advancing || hasUnconfirmedTake()) {
    if (!state.isUploading && !state.advancing) {
      showUploadError("This take is not confirmed saved. Use Retry upload before recording another take.");
    }
    return;
  }
  if (state.captureStop && !state.captureStop.finished) {
    voiceGuide.pause("The previous recording is still finishing. Wait before starting another take.");
    return;
  }
  if (!isLiveConnectionReady()) {
    voiceGuide.pause("Waiting for the server connection. Resume voice guide after Connected appears.");
    setRecordingHandshakeStatus("Connecting to the server… recording has not started.");
    if (!state.ws || state.ws.readyState >= 2) connectWebSocket();
    return;
  }
  if ((state.ws.bufferedAmount || 0) > 256000) {
    voiceGuide.pause("The connection is busy sending data. Wait a moment, then Resume voice guide.");
    setRecordingHandshakeStatus("Waiting for queued data to finish… recording has not started.");
    return;
  }
  voiceGuide.cancel();
  state.lastUploadAttemptFailed = false;
  hideUploadError();

  const startRequestId = ++state.startRequestSeq;
  startDebugTimes.set(startRequestId, performance.now());
  if (startDebugTimes.size > 20) startDebugTimes.delete(startDebugTimes.keys().next().value);
  traceStart("start_requested", startRequestId);
  const awaitedStepIndex = state.currentStepIndex;
  state.pendingStartRequestId = startRequestId;
  state.recording = false;  // not actually recording yet -- only preparing

  el("record-toggle-btn").textContent = "Cancel";
  setRecordingHandshakeStatus("Preparing recording…");

  wsSend({
    type: "recording_state", active: true,
    step_index: awaitedStepIndex, start_request_id: startRequestId,
  });

  state.pendingStartTimeoutHandle = setTimeout(() => {
    if (state.pendingStartRequestId !== startRequestId) return;  // already resolved or cancelled
    traceStart("ack_timeout", startRequestId, {limit_ms: START_ACK_TIMEOUT_MS});
    invalidatePendingStart();
    setRecordingHandshakeStatus(
      "The server didn't acknowledge this recording in time -- tap Start recording to try again.",
    );
    el("record-toggle-btn").textContent = "Start recording";
    el("record-toggle-btn").disabled = false;
    // Tell the backend too, so it doesn't sit waiting on a confirmation
    // this client has already given up on -- it has its own independent
    // server-side expiry as a backstop (for a browser that can't send
    // this at all), but there's no reason not to cancel proactively when
    // we still can.
    wsSend({
      type: "recording_state", active: false,
      step_index: awaitedStepIndex, start_request_id: startRequestId,
    });
  }, START_ACK_TIMEOUT_MS);
}

/** Actually starts capturing: the video recorder AND the two overlapping
 * audio samplers together, in response to -- and only in response to -- a
 * matching "attempt_started" reply (see handleWsMessage). Both are tagged
 * with the now-confirmed `state.currentAttemptId` from this point on, so
 * neither can ever capture anything under a null, stale, or mismatched
 * attempt id.
 *
 * If the browser's own capture calls throw (e.g. a permission revoked
 * mid-session, or the chosen mimeType rejected at the last moment), that is
 * reported visibly and the backend is told via "capture_failed" to cancel
 * this preparation -- it must never be left in a state where the backend
 * thinks a confirmation might still be coming. stepIndex/attemptId/
 * startRequestId are passed in explicitly (rather than read back off
 * `state` after the fact) because by the time this runs,
 * pendingStartRequestId has already been cleared -- these are the only
 * record of exactly which request this capture attempt corresponds to. */
function beginCaptureNow(stepIndex, attemptId, startRequestId) {
  if (state.closeSaving) return;
  traceStart("camera_start_enter", startRequestId);
  try {
    state.videoChunks = [];
    state.captureStop = null;
    const takeChunks = state.videoChunks;
    const mimeType = pickSupportedMimeType();
    state.videoMimeType = mimeType || "video/webm";
    // Request smaller future files with a 720p/24fps camera preference.
    // Bitrate is an encoder hint; preserve the existing format and audio track.
    const recorderOptions = {videoBitsPerSecond: 2000000, audioBitsPerSecond: 96000};
    if (mimeType) recorderOptions.mimeType = mimeType;
    try {
      state.videoRecorder = new MediaRecorder(state.stream, recorderOptions);
    } catch (error) {
      if (error.name !== "NotSupportedError" && error.name !== "TypeError") throw error;
      state.videoRecorder = new MediaRecorder(state.stream, mimeType ? {mimeType} : undefined);
    }
    state.videoRecorder.ondataavailable = (e) => {
      if (e.data.size > 0) takeChunks.push(e.data);
    };
    const activeRecorder = state.videoRecorder;
    activeRecorder.addEventListener("stop", () => {
      if (state.videoRecorder !== activeRecorder || !state.recording) return;
      // A device/OS stop still delivers its final data before this event.
      state.captureDurationMs = state.captureStartedAt == null ? null : performance.now() - state.captureStartedAt;
      state.recording = false;
      state.captureStop = {recorder:activeRecorder,finished:true,error:null,promise:Promise.resolve()};
      invalidatePendingStart();
      state.audioSamplers.forEach(stopAudioSampler); state.audioSamplers = [];
      wsSend({type:"recording_state",active:false,step_index:stepIndex,attempt_id:attemptId});
      voiceGuide.pause("Recording was interrupted. Your captured take is kept on this page.");
      el("record-toggle-btn").textContent = "Start recording";
      setRecordingHandshakeStatus("Recording interrupted. Keep this page open to save your take.");
      setReviewStatus("The camera stopped before the shot finished. Save the captured take or retry the shot.");
      setStepWorkflowControlsBusy(false);
    });
    state.videoRecorder.start(1000);
    traceStart("camera_started", startRequestId);
    state.captureStartedAt = performance.now();
    state.captureDurationMs = null;

    const audioOnlyStream = new MediaStream(state.stream.getAudioTracks());
    const chunkMs = state.clientConfig.audio_chunk_ms;
    const overlapMs = state.clientConfig.audio_overlap_ms;
    // One independently decodable audio chunk per interval. The two old
    // full-rate streams duplicated most audio and doubled inference work.
    state.audioSamplers = [
      startSegmentedAudioRecorder(audioOnlyStream, chunkMs, 0),
    ];
  } catch (err) {
    reportCaptureStartFailure(stepIndex, attemptId, startRequestId, err);
    return;
  }

  state.recording = true;
  el("record-toggle-btn").textContent = "Stop recording";
  el("record-toggle-btn").disabled = false;
  el("request-review-btn").disabled = false;
  el("complete-step-btn").disabled = false;
  setRecordingHandshakeStatus("Recording — start speaking");

  // Correlated start handshake, step 2 of 2: tell the backend capture
  // actually started, for this EXACT (step_index, attempt_id,
  // start_request_id) -- only this confirmation (see
  // SessionState.confirm_capture_started) enables automatic Claude
  // reviews server-side. Without it, the backend never has proof the
  // browser's capture call didn't silently fail.
  wsSend({
    type: "capture_started",
    step_index: stepIndex, attempt_id: attemptId, start_request_id: startRequestId,
  });
  // Prefetch exactly one shot ahead only after real recording has started.
  prepareNextShotVoice();
}

/** The browser's own capture call (getUserMedia track access /
 * MediaRecorder construction/start) threw. Cleans up any partially-started
 * recorder, reports this visibly, resets the controls to a retryable
 * state, and tells the backend to cancel the matching preparation so it
 * can never be left waiting on a confirmation that will now never come. */
function reportCaptureStartFailure(stepIndex, attemptId, startRequestId, err) {
  traceStart("camera_failed", startRequestId);
  if (state.videoRecorder && state.videoRecorder.state !== "inactive") {
    try { state.videoRecorder.stop(); } catch (e) { /* already stopped/invalid */ }
  }
  state.videoRecorder = null;
  state.audioSamplers.forEach(stopAudioSampler);
  state.audioSamplers = [];
  state.recording = false;

  const reason = (err && err.message) || String(err);
  setRecordingHandshakeStatus(`Couldn't start recording: ${reason} -- tap Start recording to try again.`);
  el("record-toggle-btn").textContent = "Start recording";
  el("record-toggle-btn").disabled = false;

  wsSend({
    type: "capture_failed",
    step_index: stepIndex, attempt_id: attemptId, start_request_id: startRequestId,
    reason,
  });
}

/** Stops the video recorder and resolves only after its final
 * `dataavailable` AND `stop` events have both fired (per the MediaRecorder
 * spec, stop() flushes a last dataavailable before the stop event), so the
 * clip we upload is never missing its last moments. Also stops the audio
 * samplers and tells the backend recording has ended. Safe to call when
 * already stopped. */
// Stage names are sent without audio, transcript, token or file content.
function saveProgress(stage, text) {
  state.saveStage = stage;
  setRecordingHandshakeStatus(text);
  wsSend({type: "client_save_status", stage,
    step_index: state.currentStepIndex, attempt_id: state.currentAttemptId});
}

function boundedWait(promise, timeoutMs, code, message, cancel) {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      const error = new Error(message); error.code = code;
      reject(error);
      if (cancel) cancel();
    }, timeoutMs);
    Promise.resolve(promise).then(value => { clearTimeout(timer); resolve(value); },
      error => { clearTimeout(timer); reject(error); });
  });
}

// Bound BOTH the request and response-body read. A failed/lost reply is
// an unknown outcome, not proof the server failed; upload/completion retry
// reuses the same attempt identity and existing idempotency protection.
async function saveFetch(url, opts = {}, timeoutMs = state.saveTimeouts.request) {
  const trace = state.saveTiming;
  const label = opts.method === "GET" && url.endsWith("/clips") ? "Check saved clip" : url.includes("/step/complete") ? "Confirm complete"
    : url.includes("/step/retry") ? "Reset for retry"
    : url.includes("/step/advance") ? "Advance step" : "Upload and server reply";
  const metric = {label, ms: null, headersMs: null, bodyMs: null, outcome: "pending"};
  if (trace) { trace.requests.push(metric); if (trace.requests.length > 12) trace.requests.shift(); saveTimingRender(); }
  const started = performance.now();
  const controller = new AbortController();
  const operation = (async () => {
    const response = await apiFetch(url, {...opts, signal: controller.signal});
    metric.headersMs = performance.now() - started;
    metric.outcome = `HTTP ${response.status}`; saveTimingRender();
    const bodyStarted = performance.now();
    try {
      const data = await response.json();
      return {ok: response.ok, status: response.status, json: async () => data};
    } finally { metric.bodyMs = performance.now() - bodyStarted; }
  })();
  try {
    return await boundedWait(operation, timeoutMs, "save_request_timeout",
      "The server did not confirm this saving stage in time. The outcome is unknown; your take is kept locally.",
      () => controller.abort());
  } catch (error) {
    metric.outcome += error.code === "save_request_timeout" ? "; timed out (outcome unknown)" : "; request or response failed";
    throw error;
  } finally { metric.ms = performance.now() - started; saveTimingRender(); }
}

function stopRecordingCapture() {
  if (state.recording && state.captureStartedAt != null) {
    state.captureDurationMs = performance.now() - state.captureStartedAt;
  }
  wsSend({type: "recording_state", active: false,
    step_index: state.currentStepIndex, attempt_id: state.currentAttemptId});
  state.recording = false;
  invalidatePendingStart();
  el("request-review-btn").disabled = true;
  el("record-toggle-btn").textContent = "Finishing recording…";
  const recorder = state.videoRecorder;
  let stop = state.captureStop;
  if (!recorder) {
    state.audioSamplers.forEach(stopAudioSampler);state.audioSamplers=[];
    return Promise.resolve();
  }
  if (!stop || stop.recorder !== recorder) {
    stop = {recorder, finished:false, error:null, promise:null};
    state.captureStop = stop;
    // Attach BEFORE stopping anything. Marking recorder.state inactive is
    // not proof that final data/stop events have been delivered.
    stop.promise = new Promise((resolve,reject) => {
      const onStop = () => {
        recorder.removeEventListener("stop",onStop);
        recorder.removeEventListener("error",onError);
        stop.finished = true;
        if (state.captureStop === stop) {
          el("record-toggle-btn").textContent="Start recording";
          if (!isRejectedTake()) saveProgress("capture_stopped", "Recording finished. Preparing the saved clip…");
          if (!state.isUploading && !state.advancing) setStepWorkflowControlsBusy(false);
        }
        resolve();
      };
      const onError = () => {
        stop.error = new Error("The browser reported a recording error. Your captured data is kept; retry this shot if saving cannot finish.");
        stop.error.code="capture_error";reject(stop.error);
      };
      recorder.addEventListener("stop",onStop,{once:true});
      recorder.addEventListener("error",onError,{once:true});
      if (recorder.state !== "inactive") {
        try { recorder.stop(); } catch(error) { stop.error=error;reject(error); }
      }
    });
    // A late error must not become an unhandled rejection after a timeout.
    stop.promise.catch(() => {});
  }
  // Request video finalization first; audio sampler callbacks cannot keep
  // the video stop request from being issued. No hardware tracks are killed.
  state.audioSamplers.forEach(handle => {
    try { stopAudioSampler(handle); } catch(error) { /* video still finalizes */ }
  });
  state.audioSamplers=[];
  if (stop.error) return Promise.reject(stop.error);
  if (stop.finished) return Promise.resolve();
  saveProgress("capture_stopping", "Finishing recording… waiting for the browser to release the final video data.");
  return boundedWait(stop.promise,state.saveTimeouts.capture,"capture_stop_timeout",
    "The browser has not confirmed the end of this recording. Your take has not been uploaded or completed. Keep this page open and tap Retry upload; if it still fails, retry this shot.");
}

function pickSupportedMimeType() {
  const candidates = [
    "video/webm;codecs=vp8,opus",
    "video/webm;codecs=vp9,opus",
    "video/webm",
    // Safari/iOS generally cannot record WebM at all; MP4/H.264 is the
    // fallback there. See README.md's known-limitations section.
    "video/mp4",
  ];
  return candidates.find((c) => window.MediaRecorder && MediaRecorder.isTypeSupported(c));
}

function startSegmentedAudioRecorder(stream, periodMs, initialOffsetMs) {
  // `activeRecorder`/`activeTimer` let stopAudioSampler reach in and stop
  // the recorder that's running RIGHT NOW, not just prevent the next one.
  const handle = { stopped: false, activeRecorder: null, activeTimer: null };
  const audioMime = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"]
    .find((c) => window.MediaRecorder && MediaRecorder.isTypeSupported(c));

  function cycle() {
    if (handle.stopped) return;
    const chunks = [];
    const startTs = Date.now() / 1000;
    const audioSessionId = state.sessionId;
    const attemptId = state.currentAttemptId;
    const stepIndex = state.currentStepIndex;
    let rec;
    try {
      rec = new MediaRecorder(stream, audioMime ? { mimeType: audioMime } : undefined);
    } catch (err) {
      return; // give up quietly; live transcript degrades, recording is unaffected
    }
    handle.activeRecorder = rec;
    rec.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
    rec.onstop = () => {
      if (handle.activeRecorder === rec) handle.activeRecorder = null;
      const endTs = Date.now() / 1000;
      const blob = new Blob(chunks, { type: audioMime || "audio/webm" });
      if (blob.size > 0 && attemptId !== null) {
        blobToBase64(blob).then((b64) => {
          if (state.sessionId !== audioSessionId || state.currentStepIndex !== stepIndex
              || state.currentAttemptId !== attemptId || !isLiveConnectionReady()
              || (state.ws.bufferedAmount || 0) > 1024000) return;
          wsSend({
            type: "audio_chunk", start_ts: startTs, end_ts: endTs,
            step_index: stepIndex, attempt_id: attemptId,
            data: b64,
          });
        });
      }
      if (!handle.stopped) cycle();
    };
    rec.start();
    handle.activeTimer = setTimeout(() => {
      handle.activeTimer = null;
      if (rec.state !== "inactive") rec.stop();
    }, periodMs);
  }

  setTimeout(cycle, Math.max(0, initialOffsetMs));
  return handle;
}

/** Stops one audio sampler IMMEDIATELY: cancels its pending auto-stop timer
 * and, if a MediaRecorder is actively capturing right now, stops it on the
 * spot rather than letting it run to the end of its current period. Setting
 * `handle.stopped = true` alone would only suppress the *next* cycle (see
 * the `if (handle.stopped) return;` checks above) -- the recorder already
 * running would keep capturing audio for up to one more `periodMs` (several
 * seconds) after the user pressed Stop. */
function stopAudioSampler(handle) {
  handle.stopped = true;
  if (handle.activeTimer) {
    clearTimeout(handle.activeTimer);
    handle.activeTimer = null;
  }
  if (handle.activeRecorder && handle.activeRecorder.state !== "inactive") {
    handle.activeRecorder.stop(); // onstop still fires, sees handle.stopped, and will not recycle
  }
}

// ---------------------------------------------------------------------
// Live feedback rendering
// ---------------------------------------------------------------------

function renderQuality(msg) {
  const box = el("pre-record-quality");
  const txt = el("quality-text");
  // `issues` is always the truthful, currently-active set of problems --
  // it is never suppressed by a notification cooldown, so "Looking good"
  // is only ever shown when there genuinely are no active issues.
  if (msg.issues && msg.issues.length) {
    txt.textContent = msg.issues.join(" ");
    box.className = "quality-panel warn";
    if (msg.new_issues && msg.new_issues.length) {
      box.classList.add("flash");
      setTimeout(() => box.classList.remove("flash"), 700);
    }
  } else {
    txt.textContent = `Looking good (brightness ${msg.brightness}, sharpness ${msg.blur_score}).`;
    box.className = "quality-panel ok";
  }
}

function appendTranscript(msg) {
  const box = el("transcript-box");
  box.textContent = msg.full_text;
  box.scrollTop = box.scrollHeight;
  el("transcript-status").textContent = "";
}

function renderReviewStatus(msg) {
  const map = {
    requesting: "Checking this shot… recording continues.",
    listening: "Still recording. Finish the current task when you are ready.",
    busy: "A review is already in progress…",
    cooldown: "Reviewed recently -- wait a moment before the next one.",
    limit_reached: "Reached this session's Claude call limit -- further automatic reviews are paused.",
  };
  setReviewStatus(map[msg.state] || "");
}

function setReviewStatus(text) {
  el("review-status").textContent = text;
}

function renderReview(msg) {
  setReviewStatus("");
  if (msg.status === "incomplete" || msg.status === "uncertain") {
    el("review-panel").classList.add("hidden");
    setReviewStatus(msg.error ? "Review unavailable; recording continues."
      : msg.mocked ? "Mock mode: automatic decisions are disabled."
      : "Still recording. Finish the current task when you are ready.");
    return;
  }
  const panel = el("review-panel");
  panel.classList.remove("hidden");
  el("review-trigger-badge").textContent = msg.trigger;
  el("review-observation").textContent = msg.observation;
  el("review-instruction").textContent = msg.instruction;
  const flags = [];
  if (msg.status) flags.push(`status: ${msg.status}`);
  if (msg.needs_confirmation) flags.push("please confirm before moving on");
  if (msg.mocked) flags.push("mocked (no Claude API key on server)");
  if (msg.error) flags.push(`error: ${msg.error}`);
  el("review-flags").textContent = flags.join(" · ");
}

el("request-review-btn").addEventListener("click", () => {
  wsSend({ type: "request_review" });
});

// ---------------------------------------------------------------------
// Automatic step completion
//
// The backend sends this after a confirmed required line or a successful
// contextual review, and only
// once per attempt. This handler still re-checks the (step_index,
// attempt_id) pair against local state before acting, and the manual
// stop/retry/confirm/advance controls keep working throughout -- this is
// an automation of the same stop -> upload -> complete -> advance sequence
// the "Stop recording"/"Mark step complete"/"Next step" buttons perform,
// not a separate, less-safe path. The voice guide schedules the next
// recording only after narration and its own full pre-record countdown.
// ---------------------------------------------------------------------

async function handleAutoAction(msg) {
  if (state.closeSaving && msg.action !== "stop_and_retry") return;
  if (msg.action === "stop_and_retry") {
    await handleRetryAction(msg);
    return;
  }
  if (msg.action !== "stop_and_complete" || !state.recording || state.isUploading || state.advancing) return;
  if (msg.step_index !== state.currentStepIndex || msg.attempt_id !== state.currentAttemptId) {
    return;  // stale -- the user already moved on
  }
  if (state.autoActionAttemptHandled === state.currentAttemptId) {
    return;  // already handling this attempt's auto-complete
  }
  state.autoActionAttemptHandled = state.currentAttemptId;

  showAutoCompleteToast("Shot complete. Saving…");
  el("record-toggle-btn").disabled = true;

  // Fix #3: previously, a rejected fetch inside stopRecordingAndUploadThenComplete
  // or goToNextStepOrFinish would throw straight out of this function,
  // skipping the `el("record-toggle-btn").disabled = false;` at the end and
  // leaving Record stuck disabled with no visible error. Both of those
  // functions now catch their own network errors internally and return
  // false rather than throwing, but this try/catch/finally is kept too as
  // a second line of defense -- whatever happens, Record is always
  // restored and the person always sees SOME message about what happened.
  try {
    // The full automatic workflow is stop -> save -> complete -> ADVANCE: a
    // successful save+complete used to just enable the "Next step" button
    // and stop there, leaving the user stuck mid-step. It now also calls
    // goToNextStepOrFinish() itself, which correctly handles the last step
    // (no next step to advance to -> go straight to the final/review
    // screen, same as the manual "Next step" button does). The NEXT
    // recording is scheduled by the voice guide after successful advancement,
    // never while the current take is still being saved.
    const ok = await stopRecordingAndUploadThenComplete({
      manual: false,
      onCaptureStopped: () => voiceGuide.enabled
        ? voiceGuide.announce(guidancePhrases().complete) : Promise.resolve(false),
    });
    if (!ok) {
      voiceGuide.pause("Saving failed. Use Retry upload.");
      showAutoCompleteToast("Automatic completion couldn't be saved -- press Retry upload, or Mark step complete, to try again.");
      return;
    }
    showAutoCompleteToast("Step completed automatically -- moving to the next step.");
    // stopRecordingAndUploadThenComplete's own `finally` already restored
    // Record to enabled; keep it disabled across the advance step too so
    // there's no gap where the user could press it mid-automation.
    el("record-toggle-btn").disabled = true;
    const advanced = await goToNextStepOrFinish({feedbackAlreadySpoken: true});
    if (!advanced) {
      voiceGuide.pause("Advance failed. Use Next step to recover.");
      showAutoCompleteToast("Step saved, but moving to the next step failed -- press Next step to try again.");
    }
  } catch (err) {
    voiceGuide.pause("Automatic completion failed. Use the manual recovery controls.");
    showAutoCompleteToast("Automatic completion hit an unexpected error. Your recording is kept -- use Mark step complete or Next step to continue.");
  } finally {
    setStepWorkflowControlsBusy(false);
  }
}

async function handleRetryAction(msg) {
  if (msg.step_index !== state.currentStepIndex || msg.attempt_id !== state.currentAttemptId
      || state.currentAttemptId === null || !msg.reason || state.isUploading || state.advancing
      || state.stepCompletedLocally || state.autoActionAttemptHandled === state.currentAttemptId) return;
  const take = {sessionId: state.sessionId, stepIndex: state.currentStepIndex, attemptId: state.currentAttemptId};
  const stillCurrent = () => state.rejectedTake === take && isRejectedTake();
  state.autoActionAttemptHandled = state.currentAttemptId;
  state.rejectedTake = take;
  state.finishingRejectedTake = take;
  state.retryRequired = true;
  voiceGuide.cancel();
  const details = [msg.reason, msg.instruction !== msg.reason && msg.instruction].filter(Boolean).join(" ");
  el("shot-result-title").textContent = "You need to retry this shot";
  el("shot-result-reason").textContent = msg.instruction || msg.reason;
  el("shot-result-save").textContent = "This take won’t be saved. Tap Retry shot when ready.";
  el("shot-result").classList.remove("hidden");
  hideUploadError();
  if (voiceGuide.enabled) void voiceGuide.prepare([details], true);
  setStepWorkflowControlsBusy(true);
  setRecordingHandshakeStatus("Stopping this take…");
  try {
    // Wait for final capture data before discarding. Never enter the save path.
    await stopRecordingCapture();
    if (!stillCurrent()) return;
    state.videoChunks = [];
    if (voiceGuide.enabled) void voiceGuide.announce([guidancePhrases().retry, details]);
    setRecordingHandshakeStatus("Tap Retry shot when you’re ready.");
  } catch (_) {
    if (stillCurrent()) {
      state.overlayActionError = "Could not stop this take yet. Tap Retry shot to try again.";
      voiceGuide.pause(state.overlayActionError);
    }
  } finally {
    if (state.finishingRejectedTake === take) state.finishingRejectedTake = null;
    if (stillCurrent()) setStepWorkflowControlsBusy(false);
    renderCaptureOverlay();
  }
}

function showAutoCompleteToast(text) {
  const box = el("auto-complete-toast");
  box.textContent = text || "Step completed automatically.";
  box.classList.remove("hidden");
}

// ---------------------------------------------------------------------
// Step actions
// ---------------------------------------------------------------------

/** Disables every control that could re-enter stopRecordingAndUploadThenComplete
 * or otherwise interfere with it while it's running (fix #1), and restores
 * them correctly afterward regardless of outcome (fix #3). `uploadFailed`
 * keeps "Mark step complete" disabled on a failure so the visible "Retry
 * upload" button (not a re-enabled "Mark step complete") is the way
 * forward, matching the upload-error banner shown alongside it. */
function setStepWorkflowControlsBusy(busy) {
  const unconfirmed = hasUnconfirmedTake();
  const retryUpload = el("retry-upload-btn");
  retryUpload.disabled = !!busy;
  retryUpload.textContent = busy ? "Uploading…" : "Retry upload";
  if (busy && !state.finishingRejectedTake) {
    el("upload-error-box").classList.remove("hidden", "error");
    el("upload-error-text").textContent = "Saving your video… keep this page open.";
  }
  const capturePending = state.captureStop && !state.captureStop.finished && !state.captureStop.error;
  if (state.captureStop && state.captureStop.error) el("record-toggle-btn").textContent = "Retry recording";
  el("record-toggle-btn").disabled = busy || state.retryRequired || !!capturePending || unconfirmed;
  el("retry-step-btn").disabled = busy || unconfirmed;
  el("next-step-btn").disabled = busy || state.retryRequired || !state.stepCompletedLocally;
  el("complete-step-btn").disabled = busy || state.retryRequired || state.stepCompletedLocally;
  renderCaptureOverlay();
}

/** The single, shared path for finishing a step, whether triggered by the
 * "Stop recording" button, "Mark step complete", or an automatic
 * completion. Stops capture (waiting for the real final data), uploads the
 * clip, and ONLY calls the backend's /step/complete endpoint if the
 * upload actually succeeded -- a failed save never marks the step
 * complete or enables advancing. Returns true on full success.
 *
 * Fix #1 (recording race): the busy guard (`state.isUploading`) is now set
 * SYNCHRONOUSLY, before the very first `await` in this function. Previously
 * it was only set after `await stopRecordingCapture()` had already started,
 * so a second, concurrent call (e.g. an automatic completion firing while a
 * manual click is also in flight) could run right past the guard and
 * upload/complete using an incomplete recording. Now a concurrent call is
 * safely ignored (returns false immediately) rather than racing.
 *
 * Fix #3 (stuck controls on network failure): every network call below is
 * now inside a try/catch, and a `finally` block always restores the
 * Record/Retry/Next/Mark-complete controls to a consistent, usable state --
 * a rejected fetch (e.g. the device went offline mid-upload or
 * mid-completion) can no longer leave Record stuck disabled with no visible
 * error. The recording itself, and any clip that DID successfully save
 * before the failure, are preserved either way -- recovery never requires
 * re-recording or a duplicate upload.
 *
 * Phase 4 completion retries: once `uploadClip()` has returned a CONFIRMED
 * success for this exact (step_index, attempt_id) pair, that result is
 * cached in `state.savedClip` and a later retry of this whole function
 * (e.g. because /step/complete failed) skips re-uploading entirely --
 * it goes straight to retrying /step/complete. A result that is merely
 * "unknown" (uploadClip() itself threw/timed out -- we don't know whether
 * the server actually received it) is deliberately NOT cached, so a retry
 * in that case re-attempts the upload for real; the backend's own
 * (step_index, attempt_id)-keyed idempotency already makes that safe even
 * if the earlier attempt had in fact succeeded server-side. */
async function stopRecordingAndUploadThenComplete({ manual, markComplete = true, onCaptureStopped }) {
  if (isRejectedTake() || state.finishingRejectedTake) return false;
  if (state.retryRequired && markComplete) return false;
  if (state.isUploading) return false;
  const timing = saveTimingStart(), workflowStarted = performance.now();
  timing.outcome = "Saving";
  voiceGuide.cancel();
  state.isUploading = true;
  setStepWorkflowControlsBusy(true);

  const attemptId = state.currentAttemptId;
  const stepIndex = state.currentStepIndex;
  let uploadFailed = false;
  let savingActive = true, savingVoiceGeneration = null;
  const finishSavingNotice = () => {
    savingActive = false;
    if (savingVoiceGeneration !== null && voiceGuide.generation === savingVoiceGeneration) {
      voiceGuide.cancel();
    }
  };

  try {
    if (state.recording || (state.captureStop && !state.captureStop.finished)) {
      const captureStarted = performance.now();
      try { await stopRecordingCapture(); }
      finally { timing.captureMs = performance.now() - captureStarted; saveTimingRender(); }
    } else { timing.captureMs = 0; }
    timing.durationMs = state.captureDurationMs ?? null;

    // Playback starts only after the final capture data event, so feedback
    // cannot leak into the take. Do not await it before starting the upload.
    const feedback = (onCaptureStopped
      ? Promise.resolve().then(onCaptureStopped).catch(() => false) : Promise.resolve(false))
      .then(spoken => {
        if (spoken && savingActive && voiceGuide.enabled) {
          setRecordingHandshakeStatus("Saving your clip…");
          // announce() increments generation synchronously. Retain only this
          // notice's generation so completion cannot cancel a later narration.
          const notice = voiceGuide.announce(guidancePhrases().saving);
          savingVoiceGeneration = voiceGuide.generation;
          Promise.resolve(notice).catch(() => {});
        }
        return spoken;
      });

    const alreadySaved = !!state.savedClip
      && state.savedClip.stepIndex === stepIndex
      && state.savedClip.attemptId === attemptId;
    if (!alreadySaved) saveProgress("uploading", "Saving video to the server… keep this page open.");
    const uploadOk = alreadySaved || await uploadClip(stepIndex, attemptId);
    if (!uploadOk) {
      uploadFailed = true;
      showUploadError("Saving your recording failed. Your clip has been kept locally -- press Retry upload to try again.");
      return false;
    }
    state.savedClip = { stepIndex, attemptId };
    hideUploadError();
    if (!markComplete) { finishSavingNotice(); saveProgress("saved", "This take is saved."); await saveTimingFeedback(feedback); return true; }

    saveProgress("completing", "Video saved. Confirming this shot is complete…");
    const resp = await saveFetch(
      `/api/session/${state.sessionId}/step/complete?step_index=${stepIndex}&attempt_id=${attemptId}`,
      { method: "POST" },
    );
    if (!resp.ok) {
      // 409 distinguishes "no clip was actually saved for this attempt" (e.g.
      // Stop was pressed before anything was recorded) from any other
      // completion failure, so the message doesn't falsely claim the clip
      // saved when it didn't.
      let detail = "";
      try { detail = (await resp.json()).detail || ""; } catch (e) { /* ignore */ }
      const text = detail.includes("no successfully uploaded clip")
        ? "No recording was saved for this attempt, so the step can't be marked complete. Record something first, then try again."
        : "The clip saved, but the server could not mark this step complete. Press Retry upload to try again.";
      // The clip DID save in this case (only /step/complete failed), so
      // this is not an "uploadFailed" state -- the retry path (pressing
      // "Mark step complete" again, or "Retry upload") only needs to retry
      // completion, not the upload. Still show the upload-error banner
      // (it's the one visible "try again" affordance either way) without
      // forcing the controls into the stricter upload-failed layout.
      showUploadError(text);
      return false;
    }
    finishSavingNotice();
    state.stepCompletedLocally = true;
    saveProgress("completed", "Shot saved and completed.");
    await saveTimingFeedback(feedback);
    return true;
  } catch (err) {
    uploadFailed = true;
    const detail = err && err.message ? err.message : "Saving could not finish.";
    saveProgress("save_failed", detail);
    showUploadError(detail + " Captured data is kept in this tab. Use Retry upload to try saving again.");
    return false;
  } finally {
    finishSavingNotice();
    timing.workflowMs = performance.now() - workflowStarted;
    timing.outcome = state.saveStage;
    saveTimingRender();
    state.isUploading = false;
    setStepWorkflowControlsBusy(false);
    if (uploadFailed) {
      // Force "Mark step complete" to stay disabled so the visible "Retry
      // upload" button is the path forward, same as before this fix.
      el("complete-step-btn").disabled = true;
    }
  }
}

el("complete-step-btn").addEventListener("click", () => stopRecordingAndUploadThenComplete({ manual: true }));

el("retry-upload-btn").addEventListener("click", async () => {
  if (state.isUploading || state.advancing) return;
  await stopRecordingAndUploadThenComplete({ manual: true, markComplete: !state.retryRequired });
});

function showUploadError(text) {
  state.lastUploadAttemptFailed = true;
  el("upload-error-text").textContent = text;
  el("upload-error-box").classList.remove("hidden");
  el("upload-error-box").classList.add("error");
  renderCaptureOverlay();
}

function hideUploadError() {
  state.lastUploadAttemptFailed = false;
  el("upload-error-box").classList.add("hidden");
  renderCaptureOverlay();
}

el("retry-step-btn").textContent = "Retry this shot";
async function resetShot() {
  if (state.lastUploadAttemptFailed && hasUnconfirmedTake()) {
    showUploadError("This take is not confirmed saved. Use Retry upload before replacing it.");
    return false;
  }
  voiceGuide.cancel();
  if (state.finishingRejectedTake || state.isUploading || state.advancing) return false;
  try {
    if (state.recording || (state.captureStop && !state.captureStop.finished)) await stopRecordingCapture();
    invalidatePendingStart();
    const resp = await saveFetch(`/api/session/${state.sessionId}/step/retry`, { method: "POST" });
    if (!resp.ok) throw new Error("Retry rejected");
    // Do not destroy a locally retained take before a successful reset.
    state.rejectedTake = null;
    state.overlayActionError = "";
    state.videoChunks = [];
    state.captureStop = null;
    state.savedClip = null;
    state.currentAttemptId = null;
    state.retryRequired = false;
    hideUploadError();
    renderStep();
    if (state.stream) {
      el("camera-box").classList.remove("hidden");
      el("consent-box").classList.add("hidden");
    }
  } catch (err) {
    setReviewStatus("Could not reset this shot. Your take is kept; try Retry again.");
    return false;
  }
  return true;
}
el("retry-step-btn").addEventListener("click", async () => {
  voiceGuide.cancel(); guidedRetries = 0;
  if (await resetShot()) void guideShot();
});

/** Shared "advance to the next step, or finish" logic, used by both the
 * manual "Next step" button and the automatic-completion flow
 * (handleAutoAction) -- so automatic completion goes through the exact same
 * advance/finish path a human pressing the button would, including correct
 * handling of the LAST step (no next step to advance to -> go straight to
 * the final/review screen, release the camera/mic, and load the recorded
 * clips -- never silently stuck with "Next step" enabled and nothing
 * happening). With the voice guide enabled, successful advancement schedules
 * the next instructions/countdown; manual mode leaves the recorder stopped.
 *
 * Fix #3: guarded against concurrent/duplicate calls (`state.advancing`,
 * checked and set synchronously before the first await, the same pattern
 * as fix #1's `state.isUploading`), and the network call is now wrapped in
 * try/catch so a rejected fetch returns false with a visible status message
 * instead of throwing out of this function uncaught. On any failure the
 * step's completed state and saved clip are untouched, so pressing "Next
 * step" again is always a safe, side-effect-free retry -- it never
 * re-uploads or re-completes anything, it only re-attempts the advance. */
async function goToNextStepOrFinish({feedbackAlreadySpoken = false} = {}) {
  if (state.closeSaving) return false;
  if (state.advancing) return false;
  voiceGuide.cancel();
  state.advancing = true;
  try {
    saveProgress("advancing", "Shot saved. Opening the next shot…");
    const resp = await saveFetch(`/api/session/${state.sessionId}/step/advance`, { method: "POST" });
    if (!resp.ok) {
      // 409 means the step isn't marked complete yet -- shouldn't normally
      // be reachable since the button is disabled until it is, but handle
      // it defensively rather than silently doing nothing.
      setReviewStatus("This step isn't marked complete yet.");
      return false;
    }
    const data = await resp.json();
    if (data.advanced) {
      // Covers the "advance" case for the correlated start handshake and
      // the saved-clip cache: both belonged to the step being left.
      invalidatePendingStart();
      guidedRetries = 0;
      state.currentStepIndex = data.current_step_index;
      state.currentAttemptId = null;  // a fresh attempt_id arrives once recording starts again
      state.captureStop = null;
      state.savedClip = null;
      state.retryRequired = false;
      renderStep();
      if (state.stream) {
        el("camera-box").classList.remove("hidden");
        el("consent-box").classList.add("hidden");
      }
    } else {
      // No next step: this was the last one. Finish the same way regardless
      // of whether completion was manual or automatic.
      releaseMedia();
      showScreen("screen-final");
      loadClips();
    }
    if (voiceGuide.enabled) {
      if (data.advanced) setTimeout(() => { void guideShot(feedbackAlreadySpoken ? "" : guidancePhrases().next); }, 0);
      else void voiceGuide.announce(guidancePhrases().finished);
    }
    return true;
  } catch (err) {
    saveProgress("advance_failed", "The server has not confirmed the next shot. Your clip is saved. Reload this session to check its progress.");
    setReviewStatus("Could not confirm the next shot. Your clip is saved; reload this session to recover its current step.");
    return false;
  } finally {
    state.advancing = false;
    renderCaptureOverlay();
  }
}

el("next-step-btn").addEventListener("click", goToNextStepOrFinish);

// Full-clip upload with visible progress. Completion requires the server's
// successful JSON reply; sending 100% of bytes is not a saved-take confirmation.
function uploadWithProgress(url, form, timeoutMs, confirmSaved) {
  if (typeof XMLHttpRequest === "undefined") {
    return saveFetch(url, {method: "POST", body: form}, timeoutMs);
  }
  if (url.startsWith("/api/")) url = GUIDED_BASE + url;
  const trace = state.saveTiming;
  const metric = {label: "Upload and server reply", ms: null, headersMs: null,
    bodyMs: null, outcome: "pending", transferred: 0, total: null};
  if (trace) {
    trace.requests.push(metric); if (trace.requests.length > 12) trace.requests.shift();
  }
  const render = () => { if (typeof saveTimingRender === "function") saveTimingRender(); };
  const started = performance.now();
  render();
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    let settled = false, deadline, probeTimer, previousPercent = -1;
    const fail = (code, message) => {
      const error = new Error(message); error.code = code;
      finish(error);
    };
    const finish = (error, response) => {
      if (settled) return;
      settled = true; clearTimeout(deadline); clearTimeout(probeTimer);
      metric.ms = performance.now() - started;
      if (error) metric.outcome += error.code === "save_request_timeout"
        ? "; timed out (outcome unknown)" : "; request or response failed";
      xhr.onload = xhr.onerror = xhr.ontimeout = xhr.onabort = xhr.onreadystatechange = null;
      if (xhr.upload) xhr.upload.onprogress = null;
      render();
      if (error) reject(error); else resolve(response);
    };
    // Only probe after all request bytes were sent. A confirmed server file
    // can recover a lost HTTP reply without waiting for the full timeout.
    const probeSaved = async () => {
      if (settled) return;
      let confirmed = false;
      try { confirmed = await confirmSaved(); } catch (_) { /* still unknown */ }
      if (settled) return;
      if (confirmed) {
        metric.outcome = "Confirmed from server file metadata";
        finish(null, {ok: true, status: 200, json: async () => ({duplicate: true})});
        try { xhr.abort(); } catch (_) { /* bytes already sent; file confirmed */ }
      } else probeTimer = setTimeout(probeSaved, 10000);
    };
    if (xhr.upload) xhr.upload.onprogress = event => {
      if (settled) return;
      metric.transferred = event.loaded;
      metric.total = event.lengthComputable ? event.total : null;
      const percent = event.lengthComputable && event.total > 0
        ? Math.min(100, Math.floor(event.loaded * 100 / event.total)) : null;
      if (percent !== null && percent === previousPercent) return;
      previousPercent = percent;
      if (percent === 100 && typeof confirmSaved === "function") probeTimer = setTimeout(probeSaved, 10000);
      const text = percent === 100
        ? "Upload sent. Waiting for server confirmation…"
        : percent === null ? `Uploading video: ${(event.loaded / 1000000).toFixed(1)} MB sent…`
        : `Uploading video: ${percent}%… keep this page open.`;
      el("upload-error-box").classList.remove("hidden", "error");
      el("upload-error-text").textContent = text;
      el("retry-upload-btn").textContent = percent === null ? "Uploading…" : `Uploading… ${percent}%`;
      el("retry-upload-btn").disabled = true;
      setRecordingHandshakeStatus(text); render();
    };
    xhr.onreadystatechange = () => {
      if (!settled && xhr.readyState >= 2 && xhr.status && metric.headersMs === null) {
        metric.headersMs = performance.now() - started;
        metric.outcome = `HTTP ${xhr.status}`; render();
      }
    };
    xhr.onload = () => {
      if (settled) return;
      metric.headersMs ??= performance.now() - started;
      metric.outcome = `HTTP ${xhr.status}`;
      const bodyStarted = performance.now();
      let data = {};
      try {
        if (xhr.status >= 200 && xhr.status < 300) data = JSON.parse(xhr.responseText);
      } catch (_) {
        metric.bodyMs = performance.now() - bodyStarted;
        fail("invalid_upload_reply", "The server returned an unreadable upload reply. Your take is kept; retry upload."); return;
      }
      metric.bodyMs = performance.now() - bodyStarted;
      finish(null, {ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status,
        json: async () => data});
    };
    xhr.onerror = () => fail("upload_network_error", "The upload connection failed. Your take is kept; retry upload.");
    xhr.ontimeout = () => fail("save_request_timeout", "The upload was not confirmed within three minutes. Its outcome is unknown; your take is kept. Retry upload.");
    xhr.onabort = () => fail("upload_aborted", "Upload stopped without confirmation. Your take is kept; retry upload.");
    try {
      xhr.open("POST", url, true); xhr.timeout = timeoutMs; xhr.withCredentials = true;
      xhr.setRequestHeader("Accept", "application/json");
      if (ACCESS_TOKEN) xhr.setRequestHeader("X-Access-Token", ACCESS_TOKEN);
      // Never set Content-Type for FormData: the browser supplies its boundary.
      deadline = setTimeout(() => {
        fail("save_request_timeout", "The upload was not confirmed within three minutes. Its outcome is unknown; your take is kept. Retry upload.");
        try { xhr.abort(); } catch (_) { /* request may already have ended */ }
      }, timeoutMs);
      xhr.send(form);
    } catch (_) {
      fail("upload_request_error", "The upload could not start. Your take is kept; retry upload.");
    }
  });
}

// Reconcile an unknown upload outcome using server metadata, never a guessed success.
async function findConfirmedClip(sessionId, stepIndex, attemptId, bytes) {
  if (!Number.isInteger(stepIndex) || stepIndex < 0 || !Number.isInteger(attemptId) || attemptId < 0 || bytes <= 0) return false;
  if (isRejectedTake()) return false;
  try {
    const response = await saveFetch(`/api/session/${encodeURIComponent(sessionId)}/clips`,
      {method: "GET", cache: "no-store"}, 12000);
    if (!response.ok) return false;
    const clips = await response.json();
    const prefix = `step${String(stepIndex).padStart(2, "0")}_attempt${attemptId}_`;
    // Exact attempt, exact step and exact recorded byte count; ignore partials.
    const found = Array.isArray(clips) && clips.some(clip => typeof clip.filename === "string"
      && clip.filename.startsWith(prefix) && !clip.filename.includes("/") && !clip.filename.includes("\\")
      && !clip.filename.endsWith(".part") && Number.isSafeInteger(clip.size) && clip.size === bytes);
    return found && state.sessionId === sessionId && state.currentStepIndex === stepIndex
      && state.currentAttemptId === attemptId && !isRejectedTake();
  } catch (_) { return false; } // Retain the local take if checking is unavailable.
}

function isRejectedTake() {
  const take = state.rejectedTake;
  return !!take && take.sessionId === state.sessionId && take.stepIndex === state.currentStepIndex
    && take.attemptId === state.currentAttemptId;
}
function hasUnconfirmedTake() {
  return !isRejectedTake() && !state.recording && state.currentAttemptId !== null && state.videoChunks.length > 0
    && !(state.savedClip?.stepIndex === state.currentStepIndex
      && state.savedClip?.attemptId === state.currentAttemptId);
}

async function uploadClip(stepIndex, attemptId) {
  if (state.rejectedTake?.sessionId === state.sessionId
      && state.rejectedTake.stepIndex === stepIndex && state.rejectedTake.attemptId === attemptId) return false;
  if (!state.videoChunks.length) return true;  // nothing recorded; treat as a no-op success
  const blob = new Blob(state.videoChunks, { type: state.videoMimeType || "video/webm" });
  if (state.saveTiming) {
    state.saveTiming.bytes = blob.size;
    state.saveTiming.durationMs = state.captureDurationMs ?? null;
    saveTimingRender();
  }
  const uploadSessionId = state.sessionId;
  if (state.lastUploadAttemptFailed) {
    saveProgress("checking_saved", "Checking whether your video is already saved…");
    if (await findConfirmedClip(uploadSessionId, stepIndex, attemptId, blob.size)) return true;
    if (state.sessionId !== uploadSessionId || state.currentStepIndex !== stepIndex || state.currentAttemptId !== attemptId || isRejectedTake()) return false;
  }
  const ext = (state.videoMimeType || "").includes("mp4") ? "mp4" : "webm";
  const form = new FormData();
  form.append("step_index", String(stepIndex));
  form.append("step_title", state.plan[stepIndex].title);
  if (attemptId !== null) form.append("attempt_id", String(attemptId));
  form.append("file", blob, `clip.${ext}`);
  try {
    const resp = await uploadWithProgress(`/api/session/${uploadSessionId}/clips`, form, state.saveTimeouts.upload,
      () => findConfirmedClip(uploadSessionId, stepIndex, attemptId, blob.size));
    if (!resp.ok) {
      saveProgress("upload_failed", `Video upload was rejected (HTTP ${resp.status}). Captured data is kept in this tab.`);
      return false;
    }
    const data = await resp.json();
    const confirmed = !!data.filename || data.duplicate === true;
    if (!confirmed) saveProgress("upload_failed", "The server did not confirm a saved file. Your take is kept; retry upload.");
    return confirmed;
  } catch (err) {
    saveProgress("checking_saved", "The upload reply was interrupted. Checking for your saved video…");
    if (await findConfirmedClip(uploadSessionId, stepIndex, attemptId, blob.size)) return true;
    saveProgress("upload_failed", err?.message || "Video upload was not confirmed. Your captured data is kept; tap Retry upload.");
    return false;  // network error -- caller keeps state.videoChunks for a retry
  }
}

// ---------------------------------------------------------------------
// Final review screen
// ---------------------------------------------------------------------

el("refresh-clips-btn").addEventListener("click", () => { void loadClips().catch(error => {
  el("saved-shoot-status").textContent = "Could not refresh your clips. Check the connection and try again.";
}); });

/** Builds a clip URL the <video> element and the download link can use
 * directly. A plain <video src> or <a href> is a native browser request --
 * it never carries the X-Access-Token header apiFetch adds, so with
 * ACCESS_TOKEN set those requests got 401'd (playback AND download both
 * broken). The backend's access-token middleware already accepts the token
 * as a `?token=` query param (see AccessTokenMiddleware in main.py; the
 * websocket connection already uses exactly this), so appending it here is
 * enough to fix both -- and since the token stays on the URL for every
 * request the browser makes to it, including the byte-range requests a
 * video element issues while seeking, seeking keeps working too. A no-op
 * when the server has no ACCESS_TOKEN configured. */
function clipUrl(baseUrl) {
  if (baseUrl.startsWith("/api/")) baseUrl = GUIDED_BASE + baseUrl;
  if (!ACCESS_TOKEN) return baseUrl;
  const sep = baseUrl.includes("?") ? "&" : "?";
  return `${baseUrl}${sep}token=${encodeURIComponent(ACCESS_TOKEN)}`;
}

/** Renders the clip list into `containerId` (default "clips-list", the
 * final-review screen; also used by the session-recovery screen via
 * "recover-clips-list" -- see attemptSessionRecovery). Access-token
 * protection applies identically either way: this always goes through
 * apiFetch (which attaches the header), and every per-clip
 * playback/download link goes through clipUrl (which appends the token as
 * a query param, since a plain <video src>/<a href> can't carry a custom
 * header) -- there is no separate, less-protected code path for recovery. */
async function loadClips(containerId = "clips-list") {
  const resp = await apiFetch(`/api/session/${state.sessionId}/clips`);
  const clips = await resp.json();
  const list = el(containerId);
  list.innerHTML = "";
  if (!clips.length) {
    list.innerHTML = '<p class="muted">No clips uploaded yet.</p>';
    return;
  }
  clips.forEach((clip) => {
    const url = clipUrl(clip.url);
    const card = document.createElement("div");
    card.className = "clip-card";
    card.innerHTML = `
      <video controls playsinline preload="metadata" src="${escapeHtml(url)}"></video>
      <div class="muted">${escapeHtml(clip.filename)} (${Math.round(clip.size / 1024)} KB)</div>
      <div class="clip-actions">
        <a href="${url}" download="${escapeHtml(clip.filename)}">Download</a>
        <button class="secondary delete-clip-btn" data-filename="${escapeHtml(clip.filename)}">Delete</button>
      </div>`;
    list.appendChild(card);
  });
  list.querySelectorAll(".delete-clip-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await apiFetch(`/api/session/${state.sessionId}/clips/${encodeURIComponent(btn.dataset.filename)}`, {
        method: "DELETE",
      });
      loadClips(containerId);
    });
  });
}

// ---------------------------------------------------------------------
// Session recovery (?session=<id> in the URL -- see rememberSessionInUrl)
// ---------------------------------------------------------------------
//
// Distinct from resuming live filming by design: landing here (reviewing
// the topic/plan/clip list) never touches the camera/mic, never opens the
// websocket, and never changes currentStepIndex -- it is read-only. Only
// the explicit "Continue filming" button below does any of that, and even
// then it resumes AT the session's own current_step_index (never resets
// it to 0 or overwrites completed-step state), exactly like reloading the
// filming screen for a session already in progress.

el("recover-refresh-clips-btn").addEventListener("click", () => loadClips("recover-clips-list"));

el("recover-continue-btn").addEventListener("click", () => {
  voiceGuide.unlockAudio();
  const data = state.recoveredSessionData;
  if (!data) return;
  state.currentStepIndex = data.current_step_index;
  state.currentAttemptId = null;  // a fresh attempt_id arrives once recording starts
  state.savedClip = null;
  renderStep();
  showScreen("screen-film");
  connectWebSocket();
  void enableCamera();
});

function showRecoverError(message) {
  const box = el("recover-error");
  box.textContent = message;
  box.classList.remove("hidden");
  el("recover-content").classList.add("hidden");
}

function renderRecoverScreen(data) {
  el("recover-topic").textContent = data.topic;
  const doneCount = data.steps_completed.filter(Boolean).length;
  el("recover-progress").textContent =
    `${doneCount} of ${data.plan.length} step(s) completed` +
    (data.recovered ? " -- loaded from disk after a server restart." : "");
  const list = el("recover-plan-list");
  list.innerHTML = "";
  data.plan.forEach((step, i) => {
    const li = document.createElement("li");
    const status = data.steps_completed[i] ? "✅ done" : "— not completed yet";
    li.innerHTML = `<strong>${escapeHtml(step.title)}</strong> (${status})<br>${escapeHtml(step.instructions)}`;
    list.appendChild(li);
  });
  el("recover-error").classList.add("hidden");
  el("recover-content").classList.remove("hidden");
  loadClips("recover-clips-list");
}

/** Looks up `?session=<id>` at page load and, if present, tries to recover
 * that session: GET /api/session/{id} (access-token protected, same as
 * every other /api route -- see AccessTokenMiddleware) either returns the
 * session's current state (topic, plan, step-completion, whether it was
 * loaded from disk after a restart) or a clear error, which is what is
 * shown here rather than silently falling back to the topic-entry screen.
 * A missing session (404) and an invalid/missing token (401) are reported
 * with distinct, specific messages -- never a generic failure. */
async function attemptSessionRecovery(sessionId) {
  showScreen("screen-recover");
  try {
    const resp = await apiFetch(`/api/session/${encodeURIComponent(sessionId)}`);
    if (resp.status === 401) {
      showRecoverError("This link's access token is missing or invalid -- check the link and try again.");
      return;
    }
    if (resp.status === 404) {
      showRecoverError("No session was found for this link. It may have been deleted, or the link is incorrect.");
      return;
    }
    if (!resp.ok) {
      showRecoverError(`Could not load this session (server returned ${resp.status}).`);
      return;
    }
    const data = await resp.json();
    state.sessionId = sessionId;
    state.plan = data.plan;
    state.guidanceLanguage = data.guidance_language || "en-US";
    state.recoveredSessionData = data;
    renderRecoverScreen(data);
  } catch (err) {
    showRecoverError("A network error prevented loading this session -- reload the page to try again.");
  }
}

{
  const recoverSessionId = new URLSearchParams(location.search).get("session");
  if (recoverSessionId) attemptSessionRecovery(recoverSessionId);
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

// ---------------------------------------------------------------------
// Test-only hook. `module` is never defined in a real browser, so this is
// always a no-op there -- it exists purely so
// tests/frontend/test_frontend_logic.js can exercise this file's internal
// logic (automatic-completion stop/save/complete/ADVANCE handling,
// attempt-isolation message filtering, the clip-URL access-token
// passthrough, and immediate audio-sampler stop) under Node + jsdom,
// without a real browser or camera/microphone. See that file and
// README.md's "what was tested" section for what this is, and is not, a
// substitute for.
// ---------------------------------------------------------------------
if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    connectWebSocket, voiceGuide, guideShot, enableCamera, resetShot, releaseMedia,
    state, isCurrentMessage, clipUrl, stopAudioSampler, startSegmentedAudioRecorder,
    handleAutoAction, handleRetryAction, goToNextStepOrFinish, stopRecordingAndUploadThenComplete,
    renderQuality, renderStep, startRecording, stopRecordingCapture, saveFetch, boundedWait,
    handleWsMessage, uploadClip, setStepWorkflowControlsBusy,
    startFrameSampling, stopConnection, isLiveConnectionReady, beginCaptureNow, cancelPendingRecordingStart, invalidatePendingStart,
    reportCaptureStartFailure,
    START_ACK_TIMEOUT_MS, CAMERA_ACCESS_TIMEOUT_MS, CAMERA_PREVIEW_TIMEOUT_MS,
    loadClips, attemptSessionRecovery, renderRecoverScreen, rememberSessionInUrl,
  };
}

// Same-origin editor previews are suspended only while its filming iframe is visible.
(() => {
  let parent;
  try { if (window.parent === window || window.parent.location.origin !== location.origin) return; parent = window.parent; } catch (_) { return; }
  const saved = new Map(); let observer;
  const active = () => parent.location.hash === "#guided-shoot";
  const suspend = () => {
    if (!active()) return;
    for (const video of parent.document.querySelectorAll("video")) {
      if (saved.has(video) || video.srcObject) continue;
      const source = video.getAttribute("src");
      const children = [...video.querySelectorAll("source[src]")];
      if (!source && !children.length) continue;
      saved.set(video, {source,preload:video.getAttribute("preload"),autoplay:video.autoplay,
        children:children.map(node => [node,node.getAttribute("src")])});
      video.pause(); video.autoplay = false; video.preload = "none";
      video.removeAttribute("src"); children.forEach(node => node.removeAttribute("src"));
      video.load();
    }
  };
  const restoreSaved = () => {
      for (const [video,old] of saved) {
        if (!video.isConnected) continue;
        // The editor may select a NEW video during handoff. Never restore
        // the previous source over that newly selected recording.
        if (video.srcObject || video.getAttribute("src") !== null) {
          if (video.getAttribute("preload") === "none") {
            if (old.preload === null) video.removeAttribute("preload");
            else video.setAttribute("preload", old.preload);
          }
          continue;
        }
        if (old.source !== null) video.setAttribute("src",old.source);
        for (const [node,src] of old.children) if (node.isConnected && src !== null) node.setAttribute("src",src);
        if (old.preload === null) video.removeAttribute("preload"); else video.setAttribute("preload",old.preload);
        video.autoplay = old.autoplay; video.load();
      }
      saved.clear();
  };
  const sync = () => {
    if (active()) {
      suspend();
      if (!observer) { observer = new MutationObserver(suspend); observer.observe(parent.document.body,{childList:true,subtree:true}); }
    } else {
      observer?.disconnect(); observer = null;
      restoreSaved();
    }
  };
  parent.addEventListener("hashchange",sync); parent.addEventListener("popstate",sync);
  window.addEventListener("pagehide",()=>{observer?.disconnect();restoreSaved();parent.removeEventListener("hashchange",sync);parent.removeEventListener("popstate",sync)});
  sync();
})();
