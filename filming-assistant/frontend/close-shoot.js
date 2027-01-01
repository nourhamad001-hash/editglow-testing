/* Close preserves recorded shots and opens a new plan only after saving is confirmed. */
(() => {
  const open=el('close-shoot-open');if(!open)return;
  const css=document.createElement('style');css.textContent='.studio-header{flex-wrap:wrap;gap:10px}#close-shoot-open{margin-left:auto;min-height:44px;white-space:nowrap}#close-shoot-dialog{box-sizing:border-box;width:min(490px,calc(100vw - 24px));max-height:90dvh;overflow:auto;padding:24px;border:1px solid #ddd;border-radius:18px;background:white;color:#171717}#close-shoot-dialog::backdrop{background:#0009}#close-shoot-dialog .close-actions{display:flex;flex-wrap:wrap;gap:10px;margin-top:18px}#close-shoot-dialog button{min-height:44px}#close-shoot-dialog p{line-height:1.5}';document.head.append(css);
  const dialog=document.createElement('dialog');dialog.id='close-shoot-dialog';dialog.setAttribute('aria-labelledby','close-shoot-title');
  dialog.innerHTML='<h2 id="close-shoot-title">Are you sure you want to close?</h2><p>Your recorded videos will be saved.</p><p>Completed recorded shots will be kept together as one video, in order. Unrecorded shots and rejected takes are not included.</p><p id="close-shoot-message" role="status" aria-live="polite"></p><a id="close-shoot-editor-link" href="/" hidden>Open AI Director, then choose your saved shoot</a><div class="close-actions"><button type="button" id="close-shoot-save">Save &amp; new plan</button><button type="button" id="close-shoot-edit">Edit in AI Director</button><button type="button" id="close-shoot-cancel" class="secondary">Cancel</button></div>';
  document.body.append(dialog);
  const save=el('close-shoot-save'),edit=el('close-shoot-edit'),cancel=el('close-shoot-cancel'),message=el('close-shoot-message');
  let target=null,busy=false,record=null;
  const refresh=()=>{open.hidden=!state.sessionId};new MutationObserver(refresh).observe(el('app'),{subtree:true,attributes:true,attributeFilter:['class']});refresh();
  const notice=new URLSearchParams(location.search).get('shoot_saved');
  if(notice){const p=document.createElement('p');p.setAttribute('role','status');p.textContent=notice==='1'?'Your previous shoot is saved in Saved shoots. Create a new plan.':'No usable recorded shots were available to save. Create a new plan.';el('topic-form').before(p)}
  open.onclick=()=>{if(busy||!state.sessionId)return;target=state.sessionId;record=null;message.textContent='';el('close-shoot-editor-link').hidden=true;dialog.showModal();cancel.focus()};
  cancel.onclick=()=>{if(!busy)dialog.close()};dialog.addEventListener('cancel',e=>{if(busy)e.preventDefault()});
  function setBusy(on){busy=on;save.disabled=edit.disabled=cancel.disabled=on}
  async function prepare(){
    if(target!==state.sessionId)throw new Error('The filming session changed. Close this message and try again.');
    if(record)return record;
    state.closeSaving=true;voiceGuide.pause('Saving this shoot before closing…');cancelCameraOpening();cancelPendingRecordingStart();
    const deadline=Date.now()+state.saveTimeouts.upload+state.saveTimeouts.capture;
    while(state.isUploading||state.advancing||state.finishingRejectedTake){
      if(Date.now()>deadline)throw new Error('The current save has not finished. Keep this page open and retry.');
      await new Promise(resolve=>setTimeout(resolve,100));
    }
    if(target!==state.sessionId)throw new Error('The filming session changed. Try again.');
    const currentSaved=state.savedClip?.stepIndex===state.currentStepIndex&&state.savedClip?.attemptId===state.currentAttemptId;
    if(isRejectedTake()||state.retryRequired){
      if(state.recording||(state.captureStop&&!state.captureStop.finished))await stopRecordingCapture();
    }else if(state.recording||hasUnconfirmedTake()||(currentSaved&&!state.stepCompletedLocally)){
      const ok=await stopRecordingAndUploadThenComplete({manual:true,markComplete:true});
      if(!ok)throw new Error('This take was not confirmed saved. Your captured data is kept here; retry saving or cancel to review it.');
    }
    releaseMedia();stopConnection();
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),300000);
    try{
      const response=await fetch('/api/saved-shoots/sessions/'+encodeURIComponent(target)+'/close',{method:'POST',credentials:'same-origin',headers:{Accept:'application/json'},signal:controller.signal});
      let data;try{data=await response.json()}catch(_){throw new Error('The server did not return a readable saving confirmation.')}
      if(!response.ok)throw new Error(data.detail||'The server did not confirm saving.');
      if(data.session_id!==target || !['empty','saved'].includes(data.status))throw new Error('The server did not confirm this shoot.');
      record=data;return data;
    }finally{clearTimeout(timer)}
  }
  async function choose(action){
    if(busy)return;setBusy(true);message.textContent='Saving your shoot… keep this page open.';
    try{
      const saved=await prepare();
      if(action==='edit'){
        if(saved.status==='empty')throw new Error('No completed recorded shots are available yet. Cancel to record a shot, or start a new plan.');
        message.textContent='Shoot saved. Opening AI Director…';
        if(typeof window.editglowOpenSavedShoot!=='function'){
          message.textContent='Your shoot is saved. Open AI Director and select it from Saved shoots.';el('close-shoot-editor-link').hidden=false;return;
        }
        await window.editglowOpenSavedShoot(saved);dialog.close();return;
      }
      const next=new URL(location.href);next.searchParams.delete('session');next.searchParams.set('shoot_saved',saved.status==='saved'?'1':'empty');next.hash='';location.replace(next.href);
    }catch(error){message.textContent=(error.name==='AbortError'?'Saving took too long. Check your connection and retry.':error.message)+' This page has not been reset.'}
    finally{state.closeSaving=false;setBusy(false)}
  }
  save.onclick=()=>choose('new');edit.onclick=()=>choose('edit');
})();
