/* One in-flight final archive shared by the preview, Retry and editor handoff. */
(() => {
  const screen = document.getElementById('screen-final');
  const status = document.getElementById('saved-shoot-status');
  if (!screen || !status) return;
  const retry = document.createElement('button');
  retry.id = 'retry-finished-shoot'; retry.type = 'button';
  retry.textContent = 'Retry saving shoot'; retry.hidden = true;
  status.after(retry);
  const preview = document.createElement('video');
  preview.id = 'finished-shoot-preview'; preview.controls = true;
  preview.playsInline = true; preview.setAttribute('playsinline','');
  preview.preload = 'metadata'; preview.hidden = true;
  preview.style.cssText = 'width:100%;max-height:65vh;background:#111;border-radius:16px;margin:12px 0';
  retry.after(preview);
  const cache = new Map(), pending = new Map();
  function current(id) { return state.sessionId === id && screen.classList.contains('active'); }
  function failText(error) {
    if (error.name === 'AbortError') return 'The server did not confirm the combined video in time. Check your connection and try again.';
    if (error instanceof TypeError || error.name === 'SyntaxError') return 'Could not reach or read the video server. Check that ngrok is online, then try again.';
    return error.message || 'Could not save the combined video. Try again.';
  }
  window.editglowEnsureFinishedShoot = function () {
    const id = state.sessionId;
    if (!id) return Promise.reject(new Error('Open a filming session first.'));
    if (state.recording || state.isUploading || state.lastUploadAttemptFailed)
      return Promise.reject(new Error('Finish saving the current shot before opening the combined video.'));
    if (current(id) && preview.dataset.session !== id) {
      preview.hidden = true; preview.removeAttribute('src');
      retry.hidden = true; retry.textContent = 'Retry saving shoot';
    }
    if (cache.has(id)) {
      const record = cache.get(id);
      if (current(id)) {
        preview.dataset.session = id; preview.src = new URL(record.url,location.origin).href;
        preview.hidden = false; status.textContent = 'Shoot saved. Play the combined video below or open it in EditGlow.';
      }
      return Promise.resolve(record);
    }
    if (pending.has(id)) return pending.get(id);
    const work = Promise.resolve().then(async () => {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 300000);
      if (current(id)) { status.textContent = 'Putting your accepted shots together…'; retry.hidden = true; retry.disabled = true; }
      try {
        const url = new URL('/api/saved-shoots/sessions/' + encodeURIComponent(id), location.origin);
        const response = await fetch(url.href, {method:'POST',credentials:'same-origin',headers:{Accept:'application/json'},signal:controller.signal});
        let record;
        try { record = await response.json(); }
        catch (_) { throw new Error('The video server returned an unreadable reply (HTTP ' + response.status + '). Check ngrok and try again.'); }
        if (!response.ok) throw new Error(response.status === 401 ? 'Sign in to AI Director again to open this shoot.' : record.detail || 'Saving the combined video failed (HTTP ' + response.status + ').');
        if (record.status !== 'saved' || record.session_id !== id || typeof record.url !== 'string')
          throw new Error('The server has not confirmed this saved shoot. Try again.');
        const media = new URL(record.url, location.origin);
        if (media.origin !== location.origin || media.username || media.password || !/^\/api\/saved-shoots\/[a-f0-9-]+\/file$/.test(media.pathname) || media.search || media.hash)
          throw new Error('The server returned an invalid saved-video address.');
        cache.set(id,record);
        if (cache.size > 4) cache.delete(cache.keys().next().value);
        if (current(id)) {
          preview.dataset.session = id; preview.src = media.href; preview.hidden = false;
          status.textContent = 'Shoot saved. Play the combined video below or open it in EditGlow.';
        }
        return record;
      } catch (error) {
        if (current(id)) { status.textContent = failText(error) + ' Your uploaded clips have not been deleted.'; retry.hidden = false; }
        throw new Error(failText(error));
      } finally {
        clearTimeout(timer); pending.delete(id);
        if (current(id)) retry.disabled = false;
      }
    });
    pending.set(id,work);
    return work;
  };
  preview.addEventListener('error', () => {
    if (preview.hidden) return;
    status.textContent = 'The video is saved, but playback could not load. Check your connection and tap Retry playback.';
    retry.textContent = 'Retry playback'; retry.hidden = false;
  });
  retry.onclick = () => {
    const record = cache.get(state.sessionId);
    if (record) { preview.src = new URL(record.url,location.origin).href; preview.load(); retry.hidden = true; return; }
    retry.textContent = 'Retry saving shoot';
    void window.editglowEnsureFinishedShoot().catch(() => {});
  };
  function maybeSave() {
    if (screen.classList.contains('active') && state.sessionId)
      void window.editglowEnsureFinishedShoot().catch(() => {});
  }
  new MutationObserver(maybeSave).observe(screen,{attributes:true,attributeFilter:['class']});
  maybeSave();
})();
