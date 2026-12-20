/* Guidance playback coordinator. Capture remains owned by app.js. */
(function (scope) {
  class VoiceGuide {
    constructor({synth, Utterance, status, ready, start, countdown = () => {},
                 language = () => "en-US", numbers = () => ["five", "four", "three", "two", "one"],
                 remoteEnabled = () => false, context = () => "default", loadAudio, playbackStarted = () => {}, clock = globalThis}) {
      Object.assign(this, {synth, Utterance, status, ready, start, countdown, language,
        numbers, remoteEnabled, context, loadAudio, playbackStarted, clock});
      this.cancelListeners = new Set();
      this.cache = new Map(); this.queue = []; this.activeLoads = 0;
      this.cacheBytes = 0; this.maxCacheBytes = 16 * 1024 * 1024;
      this.enabled = false; this.generation = 0; this.pending = null;
    }
    cancel() {
      ++this.generation;
      for (const listener of [...this.cancelListeners]) listener();
      this.countdown(null);
      if (this.pending) this.pending();
      this.pending = null;
      try { this.synth?.cancel(); } catch (_) { /* cancellation is best effort */ }
    }
    pause(message = "Voice guide paused.") { this.enabled = false; this.cancel(); this.status(message); }
    resume() { this.enabled = true; }
    alive(g) { return this.enabled && g === this.generation && this.playContext === this.context(); }
    wait(ms, g) {
      return new Promise(resolve => {
        let timer;
        const done = () => { this.clock.clearTimeout(timer); if (this.pending === done) this.pending = null; resolve(this.alive(g)); };
        timer = this.clock.setTimeout(done, ms); this.pending = done;
      });
    }
    unlockAudio() {
      const AudioContext = this.clock.AudioContext || this.clock.webkitAudioContext;
      if (!AudioContext) return;
      try {
        this.audioContext ||= new AudioContext();
        if (this.audioContext.state === "suspended") {
          this.audioResumePromise = Promise.resolve(this.audioContext.resume()).catch(() => false);
        }
      } catch (_) { /* Report playback problems when audio is requested. */ }
    }
    // Preparation never plays audio or changes recording/review state.
    prepare(texts, urgent = false) {
      if (!this.remoteEnabled()) return Promise.resolve([]);
      return Promise.allSettled(texts.filter(Boolean).map(text => this.audioBytes(text, urgent)));
    }
    isPrepared(text) {
      const key = JSON.stringify([this.context(), this.language(), text]);
      return (this.cache.get(key)?.size || 0) > 0;
    }
    audioBytes(text, urgent = true) {
      const context = this.context(), key = JSON.stringify([context, this.language(), text]);
      let entry = this.cache.get(key);
      if (entry) {
        if (urgent && entry.job) { entry.job.urgent = true; this.pump(); }
        this.cache.delete(key); this.cache.set(key, entry);
        return entry.promise;
      }
      entry = {size: 0};
      entry.promise = new Promise((resolve, reject) => {
        entry.job = {context, text, urgent, entry, key, resolve, reject};
        this.queue.push(entry.job);
      });
      // Background errors are handled; foreground playback still reports them.
      entry.promise.catch(() => {});
      this.cache.set(key, entry); this.pump();
      return entry.promise;
    }
    pump() {
      this.queue.sort((a, b) => Number(b.urgent) - Number(a.urgent));
      while (this.activeLoads < 2 && this.queue.length) {
        const job = this.queue.shift();
        if (job.context !== this.context()) {
          this.cache.delete(job.key); job.reject(new Error("Voice session changed.")); continue;
        }
        job.entry.job = null; this.activeLoads++;
        const controller = new AbortController();
        let timer;
        const timeout = new Promise((_, reject) => {
          timer = this.clock.setTimeout(() => {
            controller.abort(); reject(new Error("Voice preparation timed out. Tap Resume voice guide."));
          }, 45000);
        });
        Promise.race([Promise.resolve().then(() => this.loadAudio(job.text, controller.signal, job.context)), timeout])
          .then(bytes => {
            if (job.context !== this.context()) throw new Error("Voice session changed.");
            job.entry.size = bytes.byteLength; this.cacheBytes += bytes.byteLength;
            job.resolve(bytes);
            for (const [key, entry] of this.cache) {
              if (this.cache.size <= 64 && this.cacheBytes <= this.maxCacheBytes) break;
              if (entry.size) { this.cache.delete(key); this.cacheBytes -= entry.size; }
            }
          }).catch(error => { this.cache.delete(job.key); job.reject(error); })
          .finally(() => { this.clock.clearTimeout(timer); this.activeLoads--; this.pump(); });
      }
    }
    async getAudio(text, g) {
      // iOS may resolve resume() after the tap handler returns. Wait for that
      // same gesture's promise instead of requiring a second tap.
      if (this.audioResumePromise) {
        let timer;
        try {
          await this.untilCancelled(Promise.race([this.audioResumePromise,
            new Promise(resolve => { timer = this.clock.setTimeout(() => resolve(false), 5000); })]), g);
        } finally { this.clock.clearTimeout(timer); }
        if (!this.alive(g)) return null;
      }
      if (!this.audioContext || this.audioContext.state !== "running") {
        throw new Error("Audio playback needs permission. Tap Resume voice guide.");
      }
      const audioKey = JSON.stringify([this.context(), this.language(), text]);
      const bytes = await this.audioBytes(text);
      const decodingEntry = this.cache.get(audioKey);
      if (!this.alive(g)) return null;
      // decodeAudioData can detach its input; retain the reusable encoded copy.
      let buffer;
      try { buffer = await this.audioContext.decodeAudioData(bytes.slice(0)); }
      catch (_) {
        const entry = this.cache.get(audioKey);
        if (entry && entry === decodingEntry) { this.cacheBytes -= entry.size || 0; this.cache.delete(audioKey); }
        throw new Error("Prepared voice audio could not play. Tap Resume voice guide to try again.");
      }
      return this.alive(g) ? buffer : null;
    }
    playAudio(buffer, g, timeoutMs) {
      if (!buffer || !this.alive(g)) return Promise.resolve(false);
      return new Promise((resolve, reject) => {
        const source = this.audioContext.createBufferSource();
        source.buffer = buffer;
        source.connect(this.audioContext.destination);
        const finish = (err, stop) => {
          if (this.pending !== cancel) return;
          this.pending = null;
          this.clock.clearTimeout(timer);
          source.onended = null;
          if (stop) {
            try { source.stop(); } catch (_) { /* Playback may never have started. */ }
          }
          source.disconnect();
          if (err) reject(err);
          else resolve(this.alive(g));
        };
        const cancel = () => finish(null, true);
        const timer = this.clock.setTimeout(() => finish(new Error("Voice did not finish. Tap Resume voice guide."), true), timeoutMs);
        this.pending = cancel;
        source.onended = () => finish(null, false);
        try { source.start(); try { this.playbackStarted(); } catch (_) { /* Visual callback only. */ } }
        catch (_) { finish(new Error("Voice could not play. Tap Resume voice guide."), true); }
      });
    }
    async speak(text, g, showStatus = true, buffer) {
      if (showStatus) this.status("Playing voice guidance…");
      if (this.remoteEnabled()) {
        return this.playAudio(buffer || await this.getAudio(text, g), g, showStatus ? 90000 : 4000);
      }
      if (!this.synth || !this.Utterance) return Promise.reject(new Error("Voice unavailable. Use a supported voice/browser, Resume voice guide, or record manually."));
      return new Promise((resolve, reject) => {
        const utterance = new this.Utterance(text);
        utterance.lang = this.language();
      utterance.onstart = () => { if (this.alive(g)) { try { this.playbackStarted(); } catch (_) { /* Visual callback only. */ } } };
        let settled = false, timeout;
        const finish = (err) => {
          if (settled) return; settled = true; this.clock.clearTimeout(timeout);
          utterance.onend = utterance.onerror = utterance.onstart = null;
          if (this.pending === cancel) this.pending = null;
          if (err) reject(err); else resolve(this.alive(g));
        };
        const cancel = () => finish(); this.pending = cancel;
        utterance.onend = () => finish();
        utterance.onerror = event => finish(new Error("Voice could not play (" + (event.error || "unknown") + "). Tap Resume voice guide or record manually."));
        timeout = this.clock.setTimeout(() => finish(new Error("Voice did not finish. Tap Resume voice guide or record manually.")), showStatus ? 90000 : 4000);
        try { this.synth.speak(utterance); } catch (err) { finish(err); }
      });
    }
    audioPreparation(text) {
      return this.remoteEnabled() ? this.audioBytes(text).catch(() => {}) : Promise.resolve();
    }
    untilCancelled(operation, g) {
      return new Promise((resolve, reject) => {
        const cancel = () => { this.cancelListeners.delete(cancel); resolve(false); };
        this.cancelListeners.add(cancel);
        Promise.resolve(operation).then(value => {
          this.cancelListeners.delete(cancel); resolve(this.alive(g) && value);
        }, error => { this.cancelListeners.delete(cancel); reject(error); });
        if (!this.alive(g)) cancel();
      });
    }
    async announce(text) {
      if (!this.enabled) return false;
      this.cancel(); this.playContext = this.context(); const g = this.generation;
      try {
        for (const part of (Array.isArray(text) ? text : [text]).filter(Boolean)) {
          if (!this.alive(g) || !(await this.untilCancelled(this.speak(part, g), g))) return false;
        }
        return this.alive(g);
      } catch (err) { if (this.alive(g)) this.pause(err.message); return false; }
    }
    async run(text, identity) {
      if (!this.enabled) return false;
      this.cancel(); this.playContext = this.context(); const g = this.generation; this.identity = identity;
      try {
        this.status("Preparing camera and connection…");
        for (let n = 0; !this.ready(); n++) {
          if (n >= 100) throw new Error("Camera or connection not ready. Reconnect, then Resume voice guide.");
          if (!(await this.wait(100, g))) return false;
        }
        const texts = (Array.isArray(text) ? text : [text]).filter(Boolean);
        const numbers = this.numbers();
        // Both requests are deduplicated with preparation started when the plan arrived.
        // Decode all five numbers before displaying any countdown digit.
        for (const part of texts) void this.audioPreparation(part);
        const numberBuffers = this.remoteEnabled()
          ? Promise.all(numbers.map(word => this.getAudio(word, g))) : Promise.resolve([]);
        numberBuffers.catch(() => {});
        for (const part of texts) {
          if (!this.alive(g) || !(await this.speak(part, g))) return false;
        }
        if (!this.alive(g)) return false;
        const buffers = await numberBuffers;
        if (!this.alive(g)) return false;
        const now = () => this.clock.Date?.now() ?? Date.now();
        for (const [index, word] of numbers.entries()) {
          if (!this.alive(g)) return false;
          if (!this.ready()) throw new Error("Recording is no longer ready. Resume voice guide when ready.");
          const digit = numbers.length - index;
          const deadline = now() + 1000;
          this.countdown(digit);
          this.status(`Recording starts in ${digit}. Pause automatic starts to cancel.`);
          if (!(await this.speak(word, g, false, buffers[index]))) return false;
          const remaining = deadline - now();
          if (remaining > 0 && !(await this.wait(remaining, g))) return false;
        }
        this.countdown(null);
        if (!this.alive(g) || !this.ready()) return false;
        this.status("Preparing recording… Wait for ‘Recording — start speaking’.");
        this.start(); return true;
      } catch (err) {
        if (this.alive(g)) this.pause(err.message);
        return false;
      }
    }
  }
  if (typeof module !== "undefined" && module.exports) module.exports = VoiceGuide;
  else scope.VoiceGuide = VoiceGuide;
})(globalThis);
