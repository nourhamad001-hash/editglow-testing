// Node + jsdom tests for frontend/app.js's internal logic -- see harness.js
// for how app.js (plain browser JS, no build step) is loaded here with no
// real browser, camera, or microphone. These exercise the exact bugs an
// independent review reproduced that the Python backend test suite cannot
// reach on its own, because they live entirely in app.js:
//   - automatic completion stopping/saving/completing but never ADVANCING
//     (and not handling the last step), requirement #1
//   - clip <video>/<a download> URLs not carrying the access token,
//     requirement #2
//   - attempt-isolation message filtering on the RECEIVING end (not just
//     the backend's sending end), requirement #3
//   - audio samplers not stopping their ACTIVE recorder immediately
//
// What this does NOT verify: real getUserMedia/MediaRecorder/canvas
// behavior in an actual browser on an actual device -- jsdom does not
// implement MediaRecorder, canvas pixel capture, or WebRTC at all, which is
// exactly why FakeMediaRecorder/FakeWebSocket stand in for them here. See
// README.md's "what was tested" section for the Tier 2/3 distinction.
const assert = require("assert");
const { loadApp: rawLoadApp, test, report } = require("./harness");
function loadApp(opts) {
  const loaded = rawLoadApp(opts);
  const original = loaded.app.handleAutoAction;
  loaded.app.handleAutoAction = msg => {
    const result = original(msg);
    if (loaded.app.state.completionCountdown)
      loaded.app.state.completionCountdown.deadline = Date.now() - 1;
    return result;
  };
  return loaded;
}

// --- requirement #3: isCurrentMessage (frontend-side staleness filter) ---

test("isCurrentMessage treats attempt_id:null as a preview message, always current", () => {
  const { app } = loadApp();
  app.state.currentStepIndex = 2;
  app.state.currentAttemptId = 5;
  assert.strictEqual(app.isCurrentMessage({ attempt_id: null, step_index: null }), true);
  assert.strictEqual(app.isCurrentMessage({ attempt_id: undefined }), true);
});

test("isCurrentMessage accepts an exact (step_index, attempt_id) match", () => {
  const { app } = loadApp();
  app.state.currentStepIndex = 2;
  app.state.currentAttemptId = 5;
  assert.strictEqual(app.isCurrentMessage({ step_index: 2, attempt_id: 5 }), true);
});

test("isCurrentMessage rejects a stale attempt_id for the same step", () => {
  const { app } = loadApp();
  app.state.currentStepIndex = 2;
  app.state.currentAttemptId = 5;
  assert.strictEqual(app.isCurrentMessage({ step_index: 2, attempt_id: 4 }), false);
});

test("isCurrentMessage rejects a mismatched step_index even with a matching attempt_id", () => {
  const { app } = loadApp();
  app.state.currentStepIndex = 2;
  app.state.currentAttemptId = 5;
  assert.strictEqual(app.isCurrentMessage({ step_index: 1, attempt_id: 5 }), false);
});

// --- requirement #2: clipUrl token passthrough (for <video>/<a download>) ---

test("clipUrl leaves the URL unchanged when no ACCESS_TOKEN is set", () => {
  const { app } = loadApp({ url: "https://localhost/" }); // no ?token=...
  assert.strictEqual(
    app.clipUrl("/api/session/abc/clips/clip.webm"),
    "/api/session/abc/clips/clip.webm",
  );
});

test("clipUrl appends the token as a query param when ACCESS_TOKEN is set (no existing query string)", () => {
  const { app } = loadApp({ url: "https://localhost/?token=s3cr3t" });
  assert.strictEqual(
    app.clipUrl("/api/session/abc/clips/clip.webm"),
    "/api/session/abc/clips/clip.webm?token=s3cr3t",
  );
});

test("clipUrl appends the token with '&' when the URL already has a query string", () => {
  const { app } = loadApp({ url: "https://localhost/?token=s3cr3t" });
  assert.strictEqual(
    app.clipUrl("/api/session/abc/clips/clip.webm?download=1"),
    "/api/session/abc/clips/clip.webm?download=1&token=s3cr3t",
  );
});

// --- audio sampler: stop the ACTIVE recorder immediately -----------------

test("stopAudioSampler stops the active recorder immediately, not just future cycles", () => {
  const { app } = loadApp();
  let stopCalled = false;
  const fakeRecorder = {
    state: "recording",
    stop() {
      stopCalled = true;
      this.state = "inactive";
    },
  };
  const fakeTimer = setTimeout(() => {}, 100000); // real handle, to prove clearTimeout runs on it
  const handle = { stopped: false, activeRecorder: fakeRecorder, activeTimer: fakeTimer };

  app.stopAudioSampler(handle);

  assert.strictEqual(handle.stopped, true, "handle must be marked stopped");
  assert.strictEqual(
    stopCalled, true,
    "the recorder that is ACTIVE RIGHT NOW must be stopped immediately -- " +
    "merely setting a flag that only prevents the *next* cycle (the original bug) is not enough",
  );
  assert.strictEqual(handle.activeTimer, null, "the pending auto-stop timer must be cancelled, not left to fire later");
});

test("stopAudioSampler is a no-op (does not throw) when no recorder is currently active", () => {
  const { app } = loadApp();
  const handle = { stopped: false, activeRecorder: null, activeTimer: null };
  app.stopAudioSampler(handle);
  assert.strictEqual(handle.stopped, true);
});

// --- requirement #1: automatic completion must ADVANCE (and finish correctly) ---

function setUpTwoStepAutoCompleteState(app) {
  app.state.sessionId = "sess123";
  app.state.plan = [
    { title: "Intro", instructions: "say hi", framing: "close", completion_criteria: "said hi" },
    { title: "Demo", instructions: "show it", framing: "wide", completion_criteria: "shown" },
  ];
  app.state.currentStepIndex = 0;
  app.state.currentAttemptId = 7;
  app.state.recording = true; // live take; recorder can be null in this save-workflow unit test
  app.state.videoChunks = []; // so uploadClip() is a trivial no-op success (nothing to actually upload)
  app.state.autoActionAttemptHandled = null;
}

test("handleAutoAction completes the step AND advances to the next step (not just enabling a button)", async () => {
  const calls = [];
  const { app } = loadApp({
    fetchImpl: (url, init) => {
      calls.push({ url, method: (init && init.method) || "GET" });
      if (url.includes("/step/complete")) {
        return { ok: true, status: 200, json: async () => ({ changed: true }) };
      }
      if (url.includes("/step/advance")) {
        return { ok: true, status: 200, json: async () => ({ advanced: true, current_step_index: 1, finished: false }) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  setUpTwoStepAutoCompleteState(app);

  await app.handleAutoAction({
    action: "stop_and_complete", step_index: 0, attempt_id: 7, reason: "looks done",
  });

  const completeCalls = calls.filter((c) => c.url.includes("/step/complete"));
  const advanceCalls = calls.filter((c) => c.url.includes("/step/advance"));
  assert.strictEqual(completeCalls.length, 1, "must call /step/complete exactly once");
  assert.strictEqual(
    advanceCalls.length, 1,
    "automatic completion must also call /step/advance -- this is the exact bug report: " +
    "'stops, uploads and marks the step complete, but never advances'",
  );
  assert.strictEqual(app.state.currentStepIndex, 1, "must actually have moved to the next step");
  assert.strictEqual(app.state.currentAttemptId, null, "a fresh attempt_id must be awaited, not reused from the old step");
});

test("handleAutoAction on the LAST step finishes (shows the final screen) instead of trying to advance into nothing", async () => {
  const calls = [];
  const { app, win } = loadApp({
    fetchImpl: (url, init) => {
      calls.push({ url, method: (init && init.method) || "GET" });
      if (url.includes("/step/complete")) {
        return { ok: true, status: 200, json: async () => ({ changed: true }) };
      }
      if (url.includes("/step/advance")) {
        // No next step: the backend reports advanced:false (see
        // session.py::advance_step / main.py's "finished" logic).
        return { ok: true, status: 200, json: async () => ({ advanced: false, finished: true }) };
      }
      if (url.includes("/clips")) {
        return { ok: true, status: 200, json: async () => ([]) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  setUpTwoStepAutoCompleteState(app);
  app.state.currentStepIndex = 1; // the LAST step (index 1 of a 2-step plan)

  await app.handleAutoAction({
    action: "stop_and_complete", step_index: 1, attempt_id: 7, reason: "looks done",
  });

  const advanceCalls = calls.filter((c) => c.url.includes("/step/advance"));
  assert.strictEqual(advanceCalls.length, 1);

  const finalScreen = win.document.getElementById("screen-final");
  assert.ok(
    finalScreen.classList.contains("active"),
    "the LAST step's automatic completion must land on the final/review screen, " +
    "not leave the user stuck with nothing having happened",
  );
  const clipsCalls = calls.filter((c) => c.url.includes("/clips") && c.method === "GET");
  assert.strictEqual(clipsCalls.length, 1, "must load the recorded clips for the final screen");
});

test("handleAutoAction ignores a stale message (step_index/attempt_id no longer current)", async () => {
  const calls = [];
  const { app } = loadApp({
    fetchImpl: (url, init) => {
      calls.push(url);
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  setUpTwoStepAutoCompleteState(app);

  await app.handleAutoAction({
    action: "stop_and_complete", step_index: 0, attempt_id: 999 /* stale */, reason: "x",
  });

  // Ignore the one unrelated GET /api/client-config call app.js always
  // fires once at load time -- what matters is that NOTHING session-related
  // (step/complete, step/advance, clips) happened as a result of the stale
  // auto_action message.
  const sessionCalls = calls.filter((u) => u.includes("/step/") || u.includes("/clips"));
  assert.strictEqual(sessionCalls.length, 0, "a stale auto_action message must never trigger any network call");
});

test("handleAutoAction never fires twice for the same attempt", async () => {
  let completeCount = 0;
  const { app } = loadApp({
    fetchImpl: (url) => {
      if (url.includes("/step/complete")) completeCount++;
      if (url.includes("/step/advance")) {
        return { ok: true, status: 200, json: async () => ({ advanced: true, current_step_index: 1 }) };
      }
      return { ok: true, status: 200, json: async () => ({ changed: true }) };
    },
  });
  setUpTwoStepAutoCompleteState(app);

  const msg = { action: "stop_and_complete", step_index: 0, attempt_id: 7, reason: "x" };
  await app.handleAutoAction(msg);
  await app.handleAutoAction(msg); // a duplicate auto_action for the same attempt (e.g. two reviews landing close together)

  assert.strictEqual(completeCount, 1, "must not complete the same attempt twice");
});

// --- Phase 3 fix #1: recording race in stopRecordingAndUploadThenComplete ---
//
// Drives the REAL function end-to-end (not an isolated helper): a real
// (fake) MediaRecorder whose final "dataavailable"+"stop" events fire
// ASYNCHRONOUSLY, exactly like the real MediaRecorder API, with two
// concurrent calls to the exact function the "Mark step complete" button
// and automatic completion both call.

test("stopRecordingAndUploadThenComplete: two concurrent calls upload exactly once, and only after the final chunk has arrived (fix #1)", async () => {
  const uploadSnapshots = []; // videoChunks.length at the moment each /clips POST fired
  let completeCalls = 0;
  const { app, FakeMediaRecorder } = loadApp({
    fetchImpl: (url, init) => {
      if (url.includes("/clips") && init && init.method === "POST") {
        uploadSnapshots.push(app.state.videoChunks.length);
        return { ok: true, status: 200, json: async () => ({ filename: "clip.webm", size: 10, duplicate: false }) };
      }
      if (url.includes("/step/complete")) {
        completeCalls++;
        return { ok: true, status: 200, json: async () => ({ changed: true }) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });

  app.state.sessionId = "sessRace";
  app.state.plan = [{ title: "Intro", instructions: "x", framing: "x", completion_criteria: "x" }];
  app.state.currentStepIndex = 0;
  app.state.currentAttemptId = 1;
  app.state.recording = true;
  app.state.audioSamplers = [];
  // One chunk already captured DURING recording, before "stop" is pressed.
  app.state.videoChunks = [{ size: 100 }];

  // Real MediaRecorder.stop() flushes its final "dataavailable" and then
  // fires "stop" ASYNCHRONOUSLY (a later task), never synchronously inside
  // the stop() call -- this is exactly the timing gap the original race
  // exploited. FakeMediaRecorder.asyncStop simulates that faithfully.
  FakeMediaRecorder.asyncStop = true;
  FakeMediaRecorder.asyncStopDelayMs = 15;
  const recorder = new FakeMediaRecorder();
  recorder.state = "recording";
  recorder.ondataavailable = (e) => { if (e.data.size > 0) app.state.videoChunks.push(e.data); };
  app.state.videoRecorder = recorder;

  // Two "finish" calls in flight at once -- e.g. the user double-tapping
  // "Mark step complete", or an automatic completion racing a manual click.
  const [r1, r2] = await Promise.all([
    app.stopRecordingAndUploadThenComplete({ manual: true }),
    app.stopRecordingAndUploadThenComplete({ manual: true }),
  ]);

  assert.strictEqual(
    uploadSnapshots.length, 1,
    "exactly ONE of the two concurrent calls may reach the upload step -- " +
    "the other must be ignored by the busy guard rather than racing past it",
  );
  assert.strictEqual(
    uploadSnapshots[0], 2,
    "the single upload that does happen must include the FINAL chunk (the one flushed by " +
    "MediaRecorder's asynchronous stop/dataavailable sequence) -- uploading before it arrives " +
    "is exactly the 'incomplete recording' bug this guards against",
  );
  assert.strictEqual(completeCalls, 1, "must call /step/complete exactly once, not once per racing caller");
  assert.strictEqual(
    [r1, r2].filter((r) => r === true).length, 1,
    "exactly one of the two concurrent calls succeeds; the other returns false rather than " +
    "duplicating the work",
  );
});

test("stopRecordingAndUploadThenComplete restores Record/Retry/Next controls after a successful run (fix #1 control guard)", async () => {
  const { app, win, FakeMediaRecorder } = loadApp({
    fetchImpl: (url, init) => {
      if (url.includes("/clips") && init && init.method === "POST") {
        return { ok: true, status: 200, json: async () => ({ filename: "clip.webm", size: 10, duplicate: false }) };
      }
      if (url.includes("/step/complete")) {
        return { ok: true, status: 200, json: async () => ({ changed: true }) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });

  app.state.sessionId = "sessCtrl";
  app.state.plan = [{ title: "Intro", instructions: "x", framing: "x", completion_criteria: "x" }];
  app.state.currentStepIndex = 0;
  app.state.currentAttemptId = 1;
  app.state.recording = true;
  app.state.audioSamplers = [];
  app.state.videoChunks = [{ size: 100 }];

  const recorder = new FakeMediaRecorder();
  recorder.state = "recording";
  app.state.videoRecorder = recorder;

  const ok = await app.stopRecordingAndUploadThenComplete({ manual: true });

  assert.strictEqual(ok, true);
  assert.strictEqual(win.document.getElementById("record-toggle-btn").disabled, false);
  assert.strictEqual(win.document.getElementById("retry-step-btn").disabled, false);
  assert.strictEqual(win.document.getElementById("next-step-btn").disabled, false, "Next step must be enabled after a successful completion");
  assert.strictEqual(win.document.getElementById("complete-step-btn").disabled, true, "Mark step complete should stay disabled once the step is already completed");
});

// --- Phase 4: the correlated start handshake -------------------------------
//
// Drives startRecording() itself (the real workflow) with a real (fake)
// WebSocket, reads the ACTUAL start_request_id it sends off the wire (never
// hand-picked), and simulates the backend's "attempt_started" reply arriving
// in various orders relative to stop/restart/cancel. Video and audio must
// rise and fall together -- neither one is allowed to start before a valid,
// matching acknowledgement.

function setUpRecordingState(app, FakeWebSocket) {
  app.state.sessionId = "sessAudio";
  app.state.plan = [{ title: "Intro", instructions: "x", framing: "x", completion_criteria: "x" }];
  app.state.currentStepIndex = 0;
  app.state.currentAttemptId = null; // not yet acknowledged
  app.state.stream = {
    getAudioTracks: () => [{ kind: "audio" }],
    getTracks: () => [{ stop() {} }],
  };
  // Keep the audio-sampler cycle periods tiny so any sampler a test leaves
  // running (it shouldn't, by the time it finishes -- see cleanup calls
  // below) can only ever schedule one more near-immediate, already-a-no-op
  // timer rather than one up to several seconds out.
  app.state.clientConfig.audio_chunk_ms = 10;
  app.state.clientConfig.audio_overlap_ms = 5;
  app.state.ws = new FakeWebSocket("ws://test");
}

/** Reads the start_request_id the app actually put on the wire in its most
 * recent "recording_state" send -- the real protocol value, never guessed
 * by the test -- so the simulated backend reply below is a faithful replay
 * of what a real server would echo back. */
function lastSentStartRequestId(app) {
  const sent = JSON.parse(app.state.ws.lastSent);
  assert.strictEqual(sent.type, "recording_state");
  assert.strictEqual(sent.active, true);
  assert.strictEqual(typeof sent.start_request_id, "number", "a real start_request_id must be sent on the wire");
  return sent.start_request_id;
}

function cleanUpCapture(app) {
  app.state.audioSamplers.forEach(app.stopAudioSampler);
  app.state.audioSamplers = [];
  if (app.state.videoRecorder && app.state.videoRecorder.state !== "inactive") {
    app.state.videoRecorder.stop();
  }
}

test("neither the video recorder nor audio samplers start before a valid acknowledgement (fix #1/#2)", () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();

  assert.strictEqual(app.state.videoRecorder, null, "no video recorder may exist until the handshake completes");
  assert.strictEqual(app.state.audioSamplers.length, 0, "no audio sampler may exist until the handshake completes");
  assert.strictEqual(app.state.recording, false, "must not claim to be recording while only preparing");
});

test("a matching acknowledgement starts capture exactly once, and currentAttemptId is set", () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();
  const startRequestId = lastSentStartRequestId(app);

  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: startRequestId });

  assert.strictEqual(app.state.currentAttemptId, 42);
  assert.strictEqual(app.state.recording, true);
  assert.notStrictEqual(app.state.videoRecorder, null, "the video recorder must start once acknowledged");
  assert.strictEqual(app.state.audioSamplers.length, 1, "one audio sampler must start once acknowledged");

  // A second, duplicate delivery of the SAME acknowledgement must change
  // nothing further (no second recorder/sampler set, no re-entry).
  const samplersBefore = app.state.audioSamplers;
  const recorderBefore = app.state.videoRecorder;
  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: startRequestId });
  assert.strictEqual(app.state.videoRecorder, recorderBefore, "a duplicate acknowledgement must not start a second recorder");
  assert.strictEqual(app.state.audioSamplers, samplersBefore, "a duplicate acknowledgement must not start a second set of samplers");

  cleanUpCapture(app);
});

test("an old acknowledgement arriving after Stop + Start again on the SAME step is ignored (fix #2's exact scenario)", () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  // First recording-start request.
  app.startRecording();
  const firstRequestId = lastSentStartRequestId(app);

  // The user stops before the first request is ever acknowledged, then
  // immediately starts again -- on the exact same step. A step_index check
  // alone cannot tell these two requests apart; only the unique id can.
  app.stopRecordingCapture();
  app.startRecording();
  const secondRequestId = lastSentStartRequestId(app);
  assert.notStrictEqual(firstRequestId, secondRequestId, "each start request must get its own unique id");

  // The FIRST request's acknowledgement finally shows up late, for the SAME
  // step_index, with its own (older) attempt_id.
  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: firstRequestId });

  assert.strictEqual(app.state.currentAttemptId, null, "the stale acknowledgement must not set currentAttemptId");
  assert.strictEqual(app.state.videoRecorder, null, "the stale acknowledgement must not start the video recorder");
  assert.strictEqual(app.state.audioSamplers.length, 0, "the stale acknowledgement must not start audio sampling");
  assert.strictEqual(app.state.recording, false);

  // The SECOND (current) request's own acknowledgement still works normally.
  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 43, start_request_id: secondRequestId });
  assert.strictEqual(app.state.currentAttemptId, 43);
  assert.strictEqual(app.state.recording, true);

  cleanUpCapture(app);
});

test("a cancelled start request's acknowledgement does not start capture", () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();
  const requestId = lastSentStartRequestId(app);
  app.cancelPendingRecordingStart();

  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: requestId });

  assert.strictEqual(app.state.currentAttemptId, null);
  assert.strictEqual(app.state.videoRecorder, null);
  assert.strictEqual(app.state.audioSamplers.length, 0);
});

test("an acknowledgement for a step the user has since left (wrong step_index) does not start capture", () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();
  const requestId = lastSentStartRequestId(app);
  app.state.currentStepIndex = 1; // moved on before the ack arrived

  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: requestId });

  assert.strictEqual(app.state.currentAttemptId, null);
  assert.strictEqual(app.state.videoRecorder, null);
  assert.strictEqual(app.state.audioSamplers.length, 0);
});

test("a timed-out acknowledgement is handled visibly and does not start capture when it eventually arrives", async () => {
  const { app, win, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();
  const requestId = lastSentStartRequestId(app);

  await new Promise((resolve) => setTimeout(resolve, app.START_ACK_TIMEOUT_MS + 20));

  assert.strictEqual(
    win.document.getElementById("record-toggle-btn").disabled, false,
    "after a timeout, Start recording must be retryable, not stuck",
  );
  assert.strictEqual(win.document.getElementById("record-toggle-btn").textContent, "Start recording");
  assert.notStrictEqual(
    win.document.getElementById("recording-handshake-status").textContent, "",
    "a timeout must show a visible message, not fail silently",
  );

  // The long-overdue acknowledgement for the abandoned request finally
  // arrives -- it must still be ignored.
  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: requestId });
  assert.strictEqual(app.state.currentAttemptId, null);
  assert.strictEqual(app.state.videoRecorder, null);
  assert.strictEqual(app.state.audioSamplers.length, 0);
});

// --- Phase 6: capture_started/capture_failed confirmation protocol --------
//
// The correlated start handshake's missing half: an "attempt_started"
// acknowledgement used to be treated as proof capture had started, but it
// only proves the BACKEND is ready -- it says nothing about whether the
// browser's own getUserMedia/MediaRecorder calls actually succeeded. These
// tests confirm the frontend now reports back explicitly (capture_started
// on success, capture_failed if the browser's own call throws), carrying
// the exact step/attempt/start_request_id the backend needs to tell this
// confirmation apart from a stale or unrelated one.

test("a successful capture start sends capture_started with the exact step/attempt/start_request_id", () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();
  const requestId = lastSentStartRequestId(app);
  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: requestId });

  assert.strictEqual(app.state.recording, true, "capture must actually have started");
  const sent = JSON.parse(app.state.ws.lastSent);
  assert.strictEqual(sent.type, "capture_started");
  assert.strictEqual(sent.step_index, 0);
  assert.strictEqual(sent.attempt_id, 42);
  assert.strictEqual(sent.start_request_id, requestId);

  cleanUpCapture(app);
});

test("a failed browser capture call sends capture_failed, reports it visibly, and never claims to be recording", () => {
  const { app, FakeWebSocket, FakeMediaRecorder } = loadApp();
  setUpRecordingState(app, FakeWebSocket);
  FakeMediaRecorder.throwOnConstruct = true;
  FakeMediaRecorder.throwOnConstructMessage = "NotAllowedError: permission revoked";

  app.startRecording();
  const requestId = lastSentStartRequestId(app);
  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: requestId });

  // The failure must be reported as capture_failed (NOT capture_started),
  // carrying the exact identity the backend needs to cancel the right
  // preparation.
  const sent = JSON.parse(app.state.ws.lastSent);
  assert.strictEqual(sent.type, "capture_failed");
  assert.strictEqual(sent.step_index, 0);
  assert.strictEqual(sent.attempt_id, 42);
  assert.strictEqual(sent.start_request_id, requestId);
  assert.ok(String(sent.reason).includes("permission revoked"), "the real error message must be included");

  // The UI must never claim to be recording, and must leave the user able
  // to retry rather than stuck.
  assert.strictEqual(app.state.recording, false);
  assert.strictEqual(app.state.videoRecorder, null);
  assert.strictEqual(app.state.audioSamplers.length, 0);
  // harness.js's loadApp() points global.document at this test's jsdom
  // window for the duration of the test (see its module-level comment) --
  // reading the button through the bare `document` global is the same DOM
  // app.js itself is manipulating.
  const btn = document.getElementById("record-toggle-btn");
  assert.strictEqual(btn.textContent, "Start recording");
  assert.strictEqual(btn.disabled, false);
});

test("cancelling a pending start sends the exact step_index/start_request_id being cancelled", () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();
  const requestId = lastSentStartRequestId(app);
  app.cancelPendingRecordingStart();

  const sent = JSON.parse(app.state.ws.lastSent);
  assert.strictEqual(sent.type, "recording_state");
  assert.strictEqual(sent.active, false);
  assert.strictEqual(sent.step_index, 0);
  assert.strictEqual(sent.start_request_id, requestId);
});

test("stopping a confirmed recording sends the exact step_index/attempt_id being stopped", () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();
  const requestId = lastSentStartRequestId(app);
  app.handleWsMessage({ type: "attempt_started", step_index: 0, attempt_id: 42, start_request_id: requestId });
  assert.strictEqual(app.state.recording, true);

  const messages=[];
  app.state.ws.send = raw => messages.push(JSON.parse(raw));
  app.stopRecordingCapture();

  const sent = messages.find(m => m.type === "recording_state");
  assert.strictEqual(sent.type, "recording_state");
  assert.strictEqual(sent.active, false);
  assert.strictEqual(sent.step_index, 0);
  assert.strictEqual(sent.attempt_id, 42);
});

test("a start-ack timeout also proactively cancels the preparation on the wire (not just locally)", async () => {
  const { app, FakeWebSocket } = loadApp();
  setUpRecordingState(app, FakeWebSocket);

  app.startRecording();
  const requestId = lastSentStartRequestId(app);

  await new Promise((resolve) => setTimeout(resolve, app.START_ACK_TIMEOUT_MS + 20));

  const sent = JSON.parse(app.state.ws.lastSent);
  assert.strictEqual(sent.type, "recording_state");
  assert.strictEqual(sent.active, false);
  assert.strictEqual(sent.step_index, 0);
  assert.strictEqual(sent.start_request_id, requestId);
});

// --- Phase 3 fix #3: network failures must not leave controls stuck -------

test("handleAutoAction recovers and re-enables Record when /step/complete's fetch rejects outright (fix #3)", async () => {
  const { app, win } = loadApp({
    fetchImpl: (url, init) => {
      if (url.includes("/step/complete")) {
        throw new Error("simulated network failure");
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  setUpTwoStepAutoCompleteState(app);

  await app.handleAutoAction({
    action: "stop_and_complete", step_index: 0, attempt_id: 7, reason: "looks done",
  });

  assert.strictEqual(
    win.document.getElementById("record-toggle-btn").disabled, false,
    "a rejected /step/complete fetch must never leave Record stuck disabled",
  );
  const toast = win.document.getElementById("auto-complete-toast");
  assert.strictEqual(toast.classList.contains("hidden"), false, "a visible message must be shown instead of failing silently");
});

test("handleAutoAction recovers and re-enables Record when /step/advance's fetch rejects outright (fix #3)", async () => {
  const { app, win } = loadApp({
    fetchImpl: (url, init) => {
      if (url.includes("/step/complete")) {
        return { ok: true, status: 200, json: async () => ({ changed: true }) };
      }
      if (url.includes("/step/advance")) {
        throw new Error("simulated network failure");
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  setUpTwoStepAutoCompleteState(app);

  await app.handleAutoAction({
    action: "stop_and_complete", step_index: 0, attempt_id: 7, reason: "looks done",
  });

  assert.strictEqual(
    win.document.getElementById("record-toggle-btn").disabled, false,
    "a rejected /step/advance fetch must never leave Record stuck disabled either",
  );
  assert.strictEqual(
    app.state.stepCompletedLocally, true,
    "the already-successful completion must be preserved -- a failed advance must not require re-recording or re-uploading",
  );
});

test("goToNextStepOrFinish returns false and allows a clean retry when the advance fetch rejects (fix #3)", async () => {
  let advanceAttempts = 0;
  const { app } = loadApp({
    fetchImpl: (url) => {
      if (url.includes("/step/advance")) {
        advanceAttempts++;
        if (advanceAttempts === 1) throw new Error("simulated network failure");
        return { ok: true, status: 200, json: async () => ({ advanced: true, current_step_index: 1 }) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });
  app.state.sessionId = "sessAdvance";
  app.state.plan = [
    { title: "Intro", instructions: "x", framing: "x", completion_criteria: "x" },
    { title: "Demo", instructions: "x", framing: "x", completion_criteria: "x" },
  ];
  app.state.currentStepIndex = 0;
  app.state.stepCompletedLocally = true;

  const first = await app.goToNextStepOrFinish();
  assert.strictEqual(first, false, "a rejected advance fetch must resolve to false, not throw");
  assert.strictEqual(app.state.currentStepIndex, 0, "must not have moved on from a failed advance");

  const second = await app.goToNextStepOrFinish();
  assert.strictEqual(second, true, "retrying after the earlier failure must succeed cleanly (no duplicate side effects blocking it)");
  assert.strictEqual(app.state.currentStepIndex, 1);
});

// --- Phase 4: completion retries must not resend an already-saved clip ----

test("a confirmed upload followed by a failed /step/complete causes only ONE upload across recovery", async () => {
  let uploadCount = 0;
  let completeCount = 0;
  let failComplete = true;
  const { app, FakeMediaRecorder } = loadApp({
    fetchImpl: (url, init) => {
      if (url.includes("/clips") && init && init.method === "POST") {
        uploadCount++;
        return { ok: true, status: 200, json: async () => ({ filename: "clip.webm", size: 10, duplicate: false }) };
      }
      if (url.includes("/step/complete")) {
        completeCount++;
        if (failComplete) throw new Error("simulated network failure");
        return { ok: true, status: 200, json: async () => ({ changed: true }) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });

  app.state.sessionId = "sessRetryComplete";
  app.state.plan = [{ title: "Intro", instructions: "x", framing: "x", completion_criteria: "x" }];
  app.state.currentStepIndex = 0;
  app.state.currentAttemptId = 9;
  app.state.recording = false; // already stopped before this call
  app.state.videoChunks = [{ size: 100 }]; // something real was recorded
  app.state.audioSamplers = [];
  app.state.videoRecorder = null;

  // First attempt: the upload succeeds, but /step/complete's fetch rejects.
  const first = await app.stopRecordingAndUploadThenComplete({ manual: true });
  assert.strictEqual(first, false, "must report failure when completion fails, even though the upload itself succeeded");
  assert.strictEqual(uploadCount, 1, "the upload must have happened exactly once so far");
  assert.strictEqual(completeCount, 1);
  assert.deepStrictEqual(
    app.state.savedClip, { stepIndex: 0, attemptId: 9 },
    "a confirmed successful upload must be cached for this exact (step, attempt) pair",
  );

  // Retry: this time completion succeeds. The video must NOT be re-sent.
  failComplete = false;
  const second = await app.stopRecordingAndUploadThenComplete({ manual: true });
  assert.strictEqual(second, true);
  assert.strictEqual(
    uploadCount, 1,
    "retrying completion after a confirmed upload must never re-upload the video -- " +
    "only /step/complete should be retried",
  );
  assert.strictEqual(completeCount, 2, "completion itself is retried (that's the whole point of retrying)");
});

test("an upload whose result is UNKNOWN (the response itself was lost) is retried for real, not skipped", async () => {
  let uploadCount = 0;
  const { app } = loadApp({
    fetchImpl: (url, init) => {
      if (url.includes("/clips") && init && init.method === "POST") {
        uploadCount++;
        if (uploadCount === 1) throw new Error("simulated lost response");
        return { ok: true, status: 200, json: async () => ({ filename: "clip.webm", size: 10, duplicate: false }) };
      }
      if (url.includes("/step/complete")) {
        return { ok: true, status: 200, json: async () => ({ changed: true }) };
      }
      return { ok: true, status: 200, json: async () => ({}) };
    },
  });

  app.state.sessionId = "sessUnknownUpload";
  app.state.plan = [{ title: "Intro", instructions: "x", framing: "x", completion_criteria: "x" }];
  app.state.currentStepIndex = 0;
  app.state.currentAttemptId = 3;
  app.state.recording = false;
  app.state.videoChunks = [{ size: 100 }];
  app.state.audioSamplers = [];
  app.state.videoRecorder = null;

  const first = await app.stopRecordingAndUploadThenComplete({ manual: true });
  assert.strictEqual(first, false);
  assert.strictEqual(app.state.savedClip, null, "an upload whose outcome is unknown must NOT be cached as saved");

  const second = await app.stopRecordingAndUploadThenComplete({ manual: true });
  assert.strictEqual(second, true);
  assert.strictEqual(
    uploadCount, 2,
    "an unconfirmed (response-lost) upload must be genuinely retried, relying on the backend's own " +
    "(step_index, attempt_id)-keyed idempotency to make that safe rather than a client-side cache",
  );
});

// --- Phase 6: session recovery (?session=<id>) ---------------------------
//
// Distinct from resuming live filming by design: just loading a recovery
// link must never touch the camera/mic or open the websocket -- only an
// explicit "Continue filming" click may do that, and even then it must
// resume AT the session's own current_step_index (never reset to 0 or
// silently overwrite existing progress).

function _recoveryPlan() {
  return [
    { title: "Intro", instructions: "say hi", framing: "close", completion_criteria: "said hi", requires_face: true },
    { title: "Demo", instructions: "show it", framing: "wide", completion_criteria: "shown", requires_face: false },
  ];
}

test("a valid recovery link shows the recover screen with topic/plan/progress/clips, and opens no websocket", async () => {
  const sessionData = {
    session_id: "abc123", topic: "make coffee", plan: _recoveryPlan(),
    plan_mocked: true, plan_error: null, current_step_index: 0,
    current_attempt_id: 0, steps_completed: [false, false], recovered: true,
  };
  const clipsData = [{ filename: "step00_intro_123.webm", size: 2048, url: "/api/session/abc123/clips/step00_intro_123.webm" }];
  const { app, win, FakeWebSocket } = loadApp({
    url: "https://localhost/?session=abc123",
    fetchImpl: (url) => (url.includes("/clips")
      ? { ok: true, status: 200, json: async () => clipsData }
      : { ok: true, status: 200, json: async () => sessionData }),
  });

  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.strictEqual(win.document.getElementById("screen-recover").classList.contains("active"), true);
  assert.strictEqual(win.document.getElementById("recover-topic").textContent, "make coffee");
  assert.strictEqual(win.document.getElementById("recover-error").classList.contains("hidden"), true);
  assert.ok(
    win.document.getElementById("recover-clips-list").innerHTML.includes("step00_intro_123.webm"),
    "the recovered session's saved clips must be listed",
  );
  assert.strictEqual(app.state.sessionId, "abc123");
  assert.strictEqual(app.state.recoveredSessionData.current_step_index, 0);
  assert.strictEqual(FakeWebSocket.instances.length, 0, "merely viewing a recovery link must not open the websocket");
});

test("an invalid/missing access token (401) shows a token-specific error, not a generic one", async () => {
  const { win } = loadApp({
    url: "https://localhost/?session=abc123",
    fetchImpl: () => ({ ok: false, status: 401, json: async () => ({ detail: "bad token" }) }),
  });
  await new Promise((resolve) => setTimeout(resolve, 0));

  const errBox = win.document.getElementById("recover-error");
  assert.strictEqual(errBox.classList.contains("hidden"), false);
  assert.ok(errBox.textContent.toLowerCase().includes("token"), `expected a token-specific error, got: ${errBox.textContent}`);
  assert.strictEqual(win.document.getElementById("recover-content").classList.contains("hidden"), true);
});

test("a missing session (404) shows a not-found-specific error", async () => {
  const { win } = loadApp({
    url: "https://localhost/?session=doesnotexist",
    fetchImpl: () => ({ ok: false, status: 404, json: async () => ({ detail: "not found" }) }),
  });
  await new Promise((resolve) => setTimeout(resolve, 0));

  const errBox = win.document.getElementById("recover-error");
  assert.strictEqual(errBox.classList.contains("hidden"), false);
  assert.ok(errBox.textContent.toLowerCase().includes("no session"), `expected a not-found-specific error, got: ${errBox.textContent}`);
});

test("a network error during recovery shows a visible, retryable message rather than failing silently", async () => {
  const { win } = loadApp({
    url: "https://localhost/?session=abc123",
    fetchImpl: () => { throw new Error("simulated network failure"); },
  });
  await new Promise((resolve) => setTimeout(resolve, 0));

  const errBox = win.document.getElementById("recover-error");
  assert.strictEqual(errBox.classList.contains("hidden"), false);
  assert.ok(errBox.textContent.length > 0);
});

test("'Continue filming' resumes AT the session's own current_step_index (not reset to 0) and only then opens the websocket", async () => {
  const sessionData = {
    session_id: "abcresume", topic: "make coffee", plan: _recoveryPlan(),
    plan_mocked: true, plan_error: null, current_step_index: 1,
    current_attempt_id: 3, steps_completed: [true, false], recovered: false,
  };
  const { app, win, FakeWebSocket } = loadApp({
    url: "https://localhost/?session=abcresume",
    fetchImpl: (url) => (url.includes("/clips")
      ? { ok: true, status: 200, json: async () => [] }
      : { ok: true, status: 200, json: async () => sessionData }),
  });
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.strictEqual(FakeWebSocket.instances.length, 0);

  win.document.getElementById("recover-continue-btn").click();

  assert.strictEqual(app.state.currentStepIndex, 1, "must resume at the session's actual step, never reset to 0");
  assert.strictEqual(app.state.currentAttemptId, null, "a fresh attempt_id arrives once recording starts again");
  assert.strictEqual(win.document.getElementById("screen-film").classList.contains("active"), true);
  assert.strictEqual(FakeWebSocket.instances.length, 1, "continuing filming -- not merely viewing -- is what opens the websocket");
});

test("rememberSessionInUrl puts ?session=<id> on the address bar, preserving an existing ?token=", () => {
  const { app, win } = loadApp({ url: "https://localhost/?token=abc" });
  app.rememberSessionInUrl("sess42");
  const url = new URL(win.location.href);
  assert.strictEqual(url.searchParams.get("session"), "sess42");
  assert.strictEqual(url.searchParams.get("token"), "abc", "an existing token param must survive");
});


test("Retry stops asynchronously, saves final chunk, and never completes or advances", async () => {
  const calls=[];
  const {app,win,FakeMediaRecorder}=loadApp({fetchImpl:(url,init)=>{
    calls.push(url);return {ok:true,status:200,json:async()=>({filename:"take.webm"})};
  }});
  setUpTwoStepAutoCompleteState(app);
  app.state.recording=true;app.state.audioSamplers=[];
  app.state.videoChunks=[{size:50}];
  FakeMediaRecorder.asyncStop=true;FakeMediaRecorder.asyncStopDelayMs=10;
  const rec=new FakeMediaRecorder();rec.state="recording";
  rec.ondataavailable=e=>app.state.videoChunks.push(e.data);app.state.videoRecorder=rec;
  await app.handleAutoAction({action:"stop_and_retry",step_index:0,attempt_id:7,reason:"Required red prop is blue."});
  assert.strictEqual(app.state.recording,false);
  assert.strictEqual(app.state.retryRequired,true);
  assert.strictEqual(app.state.currentStepIndex,0);
  assert.strictEqual(calls.filter(u=>u.includes("/clips")).length,1);
  assert(!calls.some(u=>u.includes("/step/complete")||u.includes("/step/advance")));
  assert.strictEqual(app.state.videoChunks.length,2);
  assert(win.document.getElementById("shot-result-reason").textContent.includes("red prop"));
  assert.strictEqual(win.document.getElementById("record-toggle-btn").disabled,true);
  assert.strictEqual(win.document.getElementById("retry-step-btn").disabled,false);
  assert.strictEqual(await app.stopRecordingAndUploadThenComplete({manual:true}),false);
});

test("Retry preserves a take after failed upload; saving it later never marks it complete", async () => {
  let fail=true;const calls=[];
  const {app,win}=loadApp({fetchImpl:(url,init)=>{
    calls.push(url);if(fail && url.endsWith("/clips")) throw new Error("offline");
    return {ok:true,status:200,json:async()=>({filename:"take.webm"})};
  }});
  setUpTwoStepAutoCompleteState(app);app.state.videoChunks=[{size:50}];
  await app.handleAutoAction({action:"stop_and_retry",step_index:0,attempt_id:7,reason:"Explicit criterion failed"});
  assert.strictEqual(app.state.videoChunks.length,1);
  assert(win.document.getElementById("shot-result-save").textContent.includes("still local"));
  fail=false;
  assert.strictEqual(await app.stopRecordingAndUploadThenComplete({manual:true,markComplete:false}),true);
  assert(!calls.some(u=>u.includes("/step/complete")||u.includes("/step/advance")));
});

test("An uncertain review stays quiet and does not stop the recording", () => {
  const {app,win}=loadApp();setUpTwoStepAutoCompleteState(app);app.state.recording=true;
  app.handleWsMessage({type:"review",step_index:0,attempt_id:7,status:"uncertain",instruction:"Keep going",mocked:false});
  assert.strictEqual(app.state.recording,true);
  assert(win.document.getElementById("review-panel").classList.contains("hidden"));
  assert.strictEqual(app.state.retryRequired,false);
});

test("Retry from a stale attempt or without an explanation is ignored", async () => {
  const {app,fetchCalls}=loadApp();setUpTwoStepAutoCompleteState(app);
  await app.handleAutoAction({action:"stop_and_retry",step_index:0,attempt_id:6,reason:"old"});
  await app.handleAutoAction({action:"stop_and_retry",step_index:0,attempt_id:7,reason:""});
  assert.strictEqual(app.state.retryRequired,false);
  assert(!fetchCalls.some(c => c.init && c.init.method === "POST"));
});

test("Opening a fresh shot clears a prior Retry-required state", () => {
  const {app,win}=loadApp();setUpTwoStepAutoCompleteState(app);
  app.state.retryRequired=true;app.renderStep();
  assert.strictEqual(app.state.retryRequired,false);
  assert.strictEqual(win.document.getElementById("record-toggle-btn").disabled,false);
});


function stuckRecorder() {
  const listeners={};
  return {state:"recording", stopCalls:0,
    addEventListener(type,fn){(listeners[type] ||= []).push(fn);},
    removeEventListener(type,fn){listeners[type]=(listeners[type]||[]).filter(f=>f!==fn);},
    stop(){this.state="inactive";this.stopCalls++;},
    emit(type){for(const fn of [...(listeners[type]||[])]) fn({});}
  };
}

test("Missing browser stop event times out visibly without uploading, completing or advancing", async () => {
  const calls=[];
  const {app,win}=loadApp({fetchImpl:(url,init)=>{calls.push(url);return {ok:true,status:200,json:async()=>({})};}});
  setUpTwoStepAutoCompleteState(app);app.state.recording=true;app.state.videoChunks=[{size:30}];
  app.state.videoRecorder=stuckRecorder();app.state.saveTimeouts.capture=10;
  await app.handleAutoAction({action:"stop_and_complete",step_index:0,attempt_id:7,reason:"goal achieved"});
  assert.strictEqual(app.state.isUploading,false);
  assert.strictEqual(app.state.videoChunks.length,1);
  assert(!calls.some(u=>u.includes("/clips")||u.includes("/step/")));
  assert(win.document.getElementById("upload-error-text").textContent.includes("browser has not confirmed"));
  assert.strictEqual(win.document.getElementById("record-toggle-btn").disabled,true);
  assert.strictEqual(win.document.getElementById("retry-upload-btn").disabled,false);
  assert.strictEqual(app.state.saveStage,"save_failed");
});

test("A late stop event can recover on Retry upload without stopping again or losing final data", async () => {
  let uploads=0,completes=0;
  const {app}=loadApp({fetchImpl:(url,init)=>{
    if(url.endsWith("/clips"))uploads++;
    if(url.includes("/step/complete"))completes++;
    return {ok:true,status:200,json:async()=>({filename:"clip.webm",changed:true})};
  }});
  setUpTwoStepAutoCompleteState(app);app.state.recording=true;app.state.videoChunks=[{size:30}];
  const rec=stuckRecorder();app.state.videoRecorder=rec;app.state.saveTimeouts.capture=10;
  assert.strictEqual(await app.stopRecordingAndUploadThenComplete({manual:true}),false);
  assert.strictEqual(await app.stopRecordingAndUploadThenComplete({manual:true}),false);
  assert.strictEqual(rec.stopCalls,1,"inactive without final event must keep waiting, never be accepted as a finished clip");
  assert.strictEqual(uploads,0);
  app.state.videoChunks.push({size:10});rec.emit("stop");
  assert.strictEqual(await app.stopRecordingAndUploadThenComplete({manual:true}),true);
  assert.strictEqual(uploads,1);assert.strictEqual(completes,1);assert.strictEqual(app.state.videoChunks.length,2);
});

test("A hung upload is bounded, retains data and never marks the step complete", async () => {
  const {app,win}=loadApp({fetchImpl:(url,init)=>url.endsWith("/clips")?new Promise(()=>{}):({ok:true,status:200,json:async()=>({})})});
  setUpTwoStepAutoCompleteState(app);app.state.videoChunks=[{size:100}];app.state.saveTimeouts.upload=10;
  assert.strictEqual(await app.stopRecordingAndUploadThenComplete({manual:true}),false);
  assert.strictEqual(app.state.videoChunks.length,1);assert.strictEqual(app.state.isUploading,false);
  assert.strictEqual(app.state.stepCompletedLocally,false);
  assert(!win.document.getElementById("upload-error-box").classList.contains("hidden"));
});

test("Network timeout also covers a response body that never finishes", async () => {
  const {app}=loadApp({fetchImpl:()=>({ok:true,status:200,json:()=>new Promise(()=>{})})});
  await assert.rejects(app.saveFetch("/api/fake",{},10),error=>error.code==="save_request_timeout");
});

test("A late data event from an abandoned recorder cannot contaminate a new take", () => {
  const {app,FakeWebSocket}=loadApp();setUpRecordingState(app,FakeWebSocket);
  app.beginCaptureNow(0,1,1);
  const oldRecorder=app.state.videoRecorder,oldChunks=app.state.videoChunks;
  app.state.audioSamplers.forEach(app.stopAudioSampler);app.state.audioSamplers=[];
  app.beginCaptureNow(0,2,2);
  oldRecorder.ondataavailable({data:{size:77}});
  assert.strictEqual(oldChunks.length,1);assert.strictEqual(app.state.videoChunks.length,0);
  app.state.audioSamplers.forEach(app.stopAudioSampler);
});

test("Native recorder error does not hang or pretend the take saved successfully", async () => {
  const {app}=loadApp();setUpTwoStepAutoCompleteState(app);app.state.recording=true;
  const rec=stuckRecorder();app.state.videoRecorder=rec;
  const pending=app.stopRecordingAndUploadThenComplete({manual:true});rec.emit("error");
  assert.strictEqual(await pending,false);assert.strictEqual(app.state.isUploading,false);
  assert.strictEqual(app.state.stepCompletedLocally,false);
});

report();
