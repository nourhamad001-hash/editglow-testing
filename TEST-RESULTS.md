# Deployment preparation and test limits

Date: 20 December 2026. Sources: the supplied editor and Filming Assistant Drive
ZIPs. Mobile APK copied byte-for-byte from the editor's mobile-downloads folder.

## Changes

- Added a hosted entrypoint and non-secret runtime defaults.
- Combined both uploaded projects; replaced the Windows-only backend locator
  with an environment-overridable Linux location.
- Private first-admin bootstrap for nourhamad001@gmail.com: no imported data,
  no destructive reset, no replacement admin on populated storage.
- Provider key handoff from the editor's private configuration to the camera
  during camera settings initialization; credentials removed from environment
  after handoff. Added Speechify key to the editor's captured-secret names.
- One shared deployment dependency set: numpy 2.2.6 / OpenCV 4.12.0.88. The
  editor originally pinned OpenCV 5.0.0.93 while camera requirements pinned
  4.10.0.84. The editor pin lacked CascadeClassifier/cascade XML in testing.
  The new shared versions pass camera cascade/YuNet/import checks and pip check.
- Entrypoint gives a new disk directory to UID/GID 10001 when launched as root,
  then drops root privileges before loading the app or serving requests.
- Docker starts the combined ASGI app, binds 0.0.0.0:$PORT, includes APK, and uses
  /data for the SQLite database, camera sessions and model cache.
- No .env, real credentials, test accounts, old job/session data, recordings,
  virtual environments or backups included.

## Passing controlled checks

Python 3.12 Linux, isolated environment; no real external provider request:

- 65 original tests passed across vision, Groq adapter/VAD, session state and
  phone save-stage diagnostics.
- 3 deployment tests passed: origin validation; initial admin and repeat-start
  preservation; combined service HTTP/WebSocket, private key handoff, fresh
  login/empty library, synthetic MP4 upload/download, APK range download and QR.
- 26 tests passed in the two older shot-flow/countdown files, with the failures
  below. Counts are per invocation; do not treat these as full app coverage.
- Dependency consistency check passed. Python source compilation and source/data
  exclusion audit are also run before packaging.

The synthetic video contains generated color frames and a tone. It is not a
real microphone, real user speech, phone camera, or mobile codec test.

## Unresolved original flow tests

Seven tests in the uploaded source fail in a separate isolated run:

1. test_no_speech_review_mid_sentence_or_due_to_camera_change
2. test_mode_and_verbatim_survive_recovery
3. test_periodic_evaluates_while_speaking_and_latches
4. test_continue_requires_new_words_and_rejects_old_generation
5. test_five_second_scheduler_during_continuous_speech
6. test_unreliable_asr_does_not_invent_success
7. test_continue_wire_protocol_reopens_same_attempt

Several expect the older continue/countdown protocol that was later removed;
others concern review triggering, plan recovery and fast test scheduling. They
need review against the intended current behavior. They were not suppressed or
marked passed, and their expectations were not rewritten to hide failures.
The deployment package preserves the uploaded camera Python/frontend logic.
The source comparison audit verifies that only deployment integration changes
were made; it does not establish that these old expectations are all obsolete.

## Not verified here

- Actual Render deployment or Docker image build (Docker unavailable here).
- Python 3.13 container runtime: source Docker uses 3.13; these controlled tests
  used 3.12. Render's first build is an additional compatibility checkpoint.
- Full live editor render through the large local speech models.
- Real Anthropic/Groq/Speechify/Higgsfield service availability, billing, keys,
  selected model availability or audio quality.
- SMTP delivery, OAuth callbacks, payment provider checkout/webhooks.
- Real Android/iPhone camera, microphone permission, playback and download UX.
- Memory capacity or latency benchmarks under the client's real workload.

This is a reviewable deployment candidate with remaining validation, not a
promise of zero errors or instant rendering. Start with a small private pilot.
