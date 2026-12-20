const assert = require('assert');
const VoiceGuide = require('../../frontend/voice-guide');
const {loadApp,test,report} = require('./harness');
const flush = async () => { for(let i=0;i<10;i++) await Promise.resolve(); };
function fixture() {
  let now=0, seq=0, tasks=new Map(), spoken=[], starts=0, ready=true, messages=[];
  const clock={setTimeout(fn,ms){const id=++seq;tasks.set(id,{fn,at:now+ms});return id;},clearTimeout(id){tasks.delete(id);}};
  const synth={speak(u){spoken.push(u);},cancel(){}};
  const guide=new VoiceGuide({synth,Utterance:class{constructor(text){this.text=text;}},clock,
    status:s=>messages.push(s),ready:()=>ready,start:()=>starts++});
  guide.resume();
  return {guide,synth,spoken,messages,get starts(){return starts;},setReady:r=>ready=r,
    async tick(ms){now+=ms;const due=[...tasks].filter(([,t])=>t.at<=now);for(const [id,t] of due){tasks.delete(id);t.fn();}await flush();},
    async countdown(){for(let i=0;i<5;i++)await this.tick(1000);}};
}
test('No capture until speech ends and a full five-second countdown passes',async()=>{
 const f=fixture(),p=f.guide.run('instructions','one');await f.tick(10000);assert.equal(f.starts,0);
 f.spoken[0].onend();await flush();await f.tick(999);assert.equal(f.starts,0);
 await f.tick(1);for(let i=0;i<3;i++)await f.tick(1000);assert.equal(f.starts,0);
 await f.tick(1000);assert(await p);assert.equal(f.starts,1);
});
test('Speech error pauses, exposes fallback and never records',async()=>{
 const f=fixture(),p=f.guide.run('instructions','one');f.spoken[0].onerror({error:'not-allowed'});
 assert.equal(await p,false);assert(!f.guide.enabled);assert(f.messages.at(-1).includes('Resume'));assert.equal(f.starts,0);
});
test('Hung speech times out visibly without pretending it ended',async()=>{
 const f=fixture(),p=f.guide.run('instructions','one');await f.tick(90000);assert.equal(await p,false);assert.equal(f.starts,0);assert(!f.guide.enabled);
});
test('Pause cancels countdown and late utterance callbacks cannot start capture',async()=>{
 const f=fixture(),p=f.guide.run('instructions','one'),late=f.spoken[0].onend;f.guide.pause();late();await f.countdown();assert.equal(await p,false);assert.equal(f.starts,0);
});
test('Replacing an old shot cancels its countdown',async()=>{
 const f=fixture(),p=f.guide.run('old','one');f.spoken[0].onend();await flush();
 const q=f.guide.run('new','two');assert.equal(await p,false);await f.countdown();assert.equal(f.starts,0);
 f.spoken[1].onend();await flush();await f.countdown();assert(await q);assert.equal(f.starts,1);
});
test('Connection loss during pre-start countdown prevents capture',async()=>{
 const f=fixture(),p=f.guide.run('instructions','one');f.spoken[0].onend();await flush();f.setReady(false);await f.tick(1000);assert.equal(await p,false);assert.equal(f.starts,0);
});
test('Wait for camera and socket before speaking',async()=>{
 const f=fixture();f.setReady(false);const p=f.guide.run('instructions','one');assert.equal(f.spoken.length,0);
 f.setReady(true);await f.tick(100);assert.equal(f.spoken.length,1);f.guide.pause();assert.equal(await p,false);
});
test('Unsupported voice has visible manual fallback',async()=>{
 const f=fixture();f.guide.synth=null;assert.equal(await f.guide.run('instructions','one'),false);assert(f.messages.at(-1).includes('manually'));
});
test('Final announcement never starts another recording',async()=>{
 const f=fixture(),p=f.guide.announce('We finished filming this video.');f.spoken[0].onend();assert(await p);await f.countdown();assert.equal(f.starts,0);
});
function appFixture(fetchImpl) {
 const l=loadApp({fetchImpl});l.app.state.plan=[{title:'First',instructions:'Say hello',framing:'Head visible',completion_criteria:'Greeting'},{title:'Second',instructions:'Wave',completion_criteria:'Wave seen'}];
 l.app.state.sessionId='unit';l.app.state.currentStepIndex=0;l.app.state.currentAttemptId=1;
 return l;
}
test('Real advance queues voice instructions for the next shot after saved completion',async()=>{
 const l=appFixture(()=>({ok:true,json:async()=>({advanced:true,current_step_index:1})}));
 let text; l.app.voiceGuide.enabled=true;l.app.voiceGuide.run=async t=>{text=t;return true;};
 assert(await l.app.goToNextStepOrFinish());await new Promise(r=>setTimeout(r,5));assert(text.includes('Complete. Next shot.'));assert(text.includes('Wave'));assert.equal(l.app.state.currentStepIndex,1);await flush();l.win.close();
});
test('Final real advance releases hardware and speaks finished message',async()=>{
 const l=appFixture(()=>({ok:true,json:async()=>({advanced:false})}));let released=0,said;
 l.app.state.stream={getTracks:()=>[{stop:()=>released++}]};l.app.voiceGuide.enabled=true;l.app.voiceGuide.announce=async t=>{said=t;};
 assert(await l.app.goToNextStepOrFinish());assert.equal(released,1);assert.equal(said,'We finished filming this video.');assert(l.win.document.getElementById('screen-final').classList.contains('active'));await flush();l.win.close();
});
test('Real retry saves first, resets identity, then queues reason and instructions',async()=>{
 const l=appFixture(()=>({ok:true,json:async()=>({})}));const a=l.app;let text;
 a.state.savedClip={stepIndex:0,attemptId:1};a.voiceGuide.enabled=true;a.voiceGuide.run=async t=>{text=t;return true;};
 await a.handleRetryAction({step_index:0,attempt_id:1,reason:'Hand was outside frame'});
 assert(text.includes('Hand was outside frame'));assert(text.includes('Say hello'));assert.equal(a.state.currentAttemptId,null);
 assert(l.fetchCalls.some(x=>x.url.endsWith('/step/retry')));assert(!l.fetchCalls.some(x=>x.url.includes('/step/complete')));await flush();l.win.close();
});
test('Failed retry save pauses automation and retains captured data',async()=>{
 const l=appFixture(()=>({ok:false,status:500,json:async()=>({})}));const a=l.app;a.voiceGuide.enabled=true;
 a.state.videoChunks=[new Blob(['take'])];await a.handleRetryAction({step_index:0,attempt_id:1,reason:'Retry'});
 assert(!a.voiceGuide.enabled);assert.equal(a.state.videoChunks.length,1);assert(!l.fetchCalls.some(x=>x.url.endsWith('/step/retry')));await flush();l.win.close();
});
test('Create opens camera before scheduling spoken shot instructions',async()=>{
 const l=appFixture(url=>({ok:true,json:async()=>url==='/api/session'?{session_id:'created',plan:[{title:'Hi',instructions:'Greet',completion_criteria:'Greeting'}]}:{}}));
 const order=[];Object.defineProperty(global.navigator,'mediaDevices',{configurable:true,value:{getUserMedia:async()=>{order.push('camera');return {getTracks:()=>[]};}}});
 l.app.voiceGuide.run=async()=>{order.push('voice');return true;};
 l.win.document.getElementById('topic-input').value='A greeting';
 l.win.document.getElementById('topic-form').dispatchEvent(new l.win.Event('submit',{cancelable:true}));
 await flush();assert.deepEqual(order,['camera','voice']);assert(l.win.document.getElementById('screen-film').classList.contains('active'));
 l.app.releaseMedia();await flush();l.win.close();
});
test('Automatic start still waits for the correlated backend acknowledgement',async()=>{
 const l=appFixture(),a=l.app;a.state.stream={getAudioTracks:()=>[],getTracks:()=>[]};a.state.ws=new l.FakeWebSocket('ws://test');
 a.startRecording();assert(!a.state.recording);const id=a.state.pendingStartRequestId;
 a.handleWsMessage({type:'attempt_started',step_index:0,attempt_id:2,start_request_id:id-1});assert(!a.state.recording);
 a.handleWsMessage({type:'attempt_started',step_index:0,attempt_id:3,start_request_id:id});assert(a.state.recording);
 await a.stopRecordingCapture();a.releaseMedia();await flush();l.win.close();
});
test('Pause button cancels an outstanding recording handshake',async()=>{
 const l=appFixture(),a=l.app;a.state.ws=new l.FakeWebSocket('ws://test');a.startRecording();const id=a.state.pendingStartRequestId;
 l.win.document.getElementById('voice-pause-btn').click();assert.equal(a.state.pendingStartRequestId,null);assert(!a.voiceGuide.enabled);
 a.handleWsMessage({type:'attempt_started',step_index:0,attempt_id:2,start_request_id:id});assert(!a.state.recording);await flush();l.win.close();
});
test('Three automatic retries are bounded; fourth verdict requires user intervention',async()=>{
 const l=appFixture(()=>({ok:true,json:async()=>({})})),a=l.app;let runs=0;a.voiceGuide.enabled=true;a.voiceGuide.run=async()=>{runs++;};
 for(let attempt=1;attempt<=4;attempt++){
  a.state.currentAttemptId=attempt;a.state.savedClip={stepIndex:0,attemptId:attempt};
  await a.handleRetryAction({step_index:0,attempt_id:attempt,reason:'Hand not visible'});
 }
 assert.equal(runs,3);assert(!a.voiceGuide.enabled);assert(l.win.document.getElementById('voice-guide-status').textContent.includes('Three'));
 await flush();l.win.close();
});
test('Pending speech does not continue after page is hidden',async()=>{
 const l=appFixture();l.app.voiceGuide.resume();Object.defineProperty(l.win.document,'hidden',{value:true});
 l.win.document.dispatchEvent(new l.win.Event('visibilitychange'));assert(!l.app.voiceGuide.enabled);await flush();l.win.close();
});
const watchdog = setTimeout(() => { console.error("FAIL: voice test suite stalled on an unresolved promise"); process.exit(1); }, 5000);
report().finally(() => clearTimeout(watchdog));
