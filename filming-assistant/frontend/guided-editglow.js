/* Open the confirmed saved MP4, with one request identity per handoff. */
(() => {
  const params = new URLSearchParams(location.search);
  const launch = params.get('editglow_launch');
  const editorOrigin = params.get('editglow_origin');
  const editorWindow = window.parent !== window ? window.parent : window.opener;
  if (!editorWindow || !/^[0-9a-f-]{36}$/.test(launch || '') || editorOrigin !== location.origin ||
      !(window.isSecureContext || /^http:\/\/(localhost|127\.0\.0\.1):8000$/.test(editorOrigin || ''))) return;
  const oldBack = document.getElementById('back-to-editglow'); if (oldBack) oldBack.hidden = true;
  const controls = [...document.querySelectorAll('[data-guided-export]')];
  let active = null, sequence = 0;
  function finish(message, task) {
    if (task !== active) return;
    clearTimeout(task?.timer); active = null;
    for (const c of controls) { c.querySelector('button').disabled = false; c.querySelector('[role=status]').textContent = message; }
  }
  window.addEventListener('message',event => {
    const task = active;
    if (!task || event.origin !== editorOrigin || event.source !== editorWindow ||
        event.data?.type !== 'editglow-guided-received' || event.data.launch !== launch ||
        event.data.session !== task.session || event.data.request !== task.request) return;
    finish(event.data.ok ? 'Video opened in EditGlow.' : event.data.error || 'EditGlow could not open the saved video. Try again.',task);
  });
  window.addEventListener('pagehide',()=>{if(active)finish('Open the saved video again when you return.',active)});
  for (const c of controls) {
    c.hidden = false;
    c.querySelector('button').onclick = async () => {
      if (active) return;
      const task = {session:state.sessionId,request:Date.now()+'-'+(++sequence),timer:null};
      active = task;
      if (editorWindow.closed) return finish('Open this shoot from EditGlow to send it.',task);
      for (const item of controls) { item.querySelector('button').disabled = true; item.querySelector('[role=status]').textContent = 'Opening your saved video…'; }
      try {
        const record = await window.editglowEnsureFinishedShoot();
        if (active !== task) return;
        if (task.session !== state.sessionId || record.session_id !== task.session)
          throw new Error('The filming session changed. Open the current shoot again.');
        task.timer = setTimeout(() => finish('EditGlow has not confirmed opening the video. Check your connection and try again.',task),185000);
        editorWindow.postMessage({type:'editglow-guided-saved',launch,session:task.session,request:task.request,record},editorOrigin);
      } catch (error) { finish(error.message || 'Could not open the saved video. Try again.',task); }
    };
  }
})();
