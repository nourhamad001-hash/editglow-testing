/* Share one confirmed saved video with the same-origin editor, including Close -> Edit. */
(() => {
  const params = new URLSearchParams(location.search);
  const launch = params.get('editglow_launch'), editorOrigin = params.get('editglow_origin');
  const editorWindow = window.parent !== window ? window.parent : window.opener;
  if (!editorWindow || !/^[0-9a-f-]{36}$/.test(launch || '') || editorOrigin !== location.origin ||
      !(window.isSecureContext || /^http:\/\/(localhost|127\.0\.0\.1):8000$/.test(editorOrigin || ''))) return;
  const oldBack=document.getElementById('back-to-editglow');if(oldBack)oldBack.hidden=true;
  const controls=[...document.querySelectorAll('[data-guided-export]')];
  let active=null,sequence=0;
  function finish(message,task,ok=false){
    if(task!==active)return;
    clearTimeout(task.timer);active=null;
    for(const c of controls){c.querySelector('button').disabled=false;c.querySelector('[role=status]').textContent=message}
    if(ok)task.resolve();else task.reject(new Error(message));
  }
  window.addEventListener('message',event=>{
    const task=active;
    if(!task || event.origin!==editorOrigin || event.source!==editorWindow ||
       event.data?.type!=='editglow-guided-received' || event.data.launch!==launch ||
       event.data.session!==task.session || event.data.request!==task.request)return;
    finish(event.data.ok?'Video opened in EditGlow.':event.data.error||'AI Director could not open the saved video. Try again.',task,!!event.data.ok);
  });
  window.addEventListener('pagehide',()=>{if(active)finish('Open the saved video again when you return.',active)});
  window.editglowOpenSavedShoot=record=>{
    if(active)return Promise.reject(new Error('A video is already opening. Please wait.'));
    if(editorWindow.closed)return Promise.reject(new Error('Open this shoot from AI Director to send it.'));
    if(record?.session_id!==state.sessionId || record.status!=='saved')return Promise.reject(new Error('The filming session changed. Open the current shoot again.'));
    const media=new URL(record.url,location.origin);
    if(media.origin!==location.origin || media.pathname!=='/api/saved-shoots/'+record.id+'/file' || media.search || media.hash)
      return Promise.reject(new Error('The server returned an invalid saved-video address.'));
    return new Promise((resolve,reject)=>{
      const task={session:state.sessionId,request:Date.now()+'-'+(++sequence),timer:null,resolve,reject};active=task;
      for(const c of controls){c.querySelector('button').disabled=true;c.querySelector('[role=status]').textContent='Opening your saved video…'}
      task.timer=setTimeout(()=>finish('AI Director has not confirmed opening the video. Your shoot is saved; try again.',task),185000);
      try{editorWindow.postMessage({type:'editglow-guided-saved',launch,session:task.session,request:task.request,record},editorOrigin)}
      catch(error){finish(error.message||'Could not open the saved video.',task)}
    });
  };
  for(const c of controls){c.hidden=false;c.querySelector('button').onclick=async()=>{
    if(active||state.closeSaving)return;
    const b=c.querySelector('button');b.disabled=true;
    try{const record=await window.editglowEnsureFinishedShoot();await window.editglowOpenSavedShoot(record)}
    catch(error){c.querySelector('[role=status]').textContent=error.message||'Could not open the saved video.'}
    finally{b.disabled=false}
  }}
})();
