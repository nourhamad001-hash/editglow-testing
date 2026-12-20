const assert = require('assert');
const {loadApp, test, report} = require('./harness');
function setup() {
  const loaded=loadApp(); const {app}=loaded;
  app.state.currentStepIndex=0;app.state.currentAttemptId=7;app.state.recording=true;
  app.state.ws=new loaded.FakeWebSocket('ws://test');
  return loaded;
}
const message={action:'stop_and_complete',step_index:0,attempt_id:7,review_generation:2};
function withClock(run) {
  const realNow=Date.now, realSet=global.setInterval,realClear=global.clearInterval;
  let now=1000,tick;
  Date.now=()=>now;global.setInterval=fn=>{tick=fn;return 123;};global.clearInterval=()=>{};
  try {return run({at:n=>{now=n;tick();}});}
  finally {Date.now=realNow;global.setInterval=realSet;global.clearInterval=realClear;}
}
test('Countdown lasts five seconds and speech/transcript events do not cancel it',async()=>{
  const {app}=setup();let result;
  withClock(clock=>{
    result=app.waitForCompletionCountdown(message);
    clock.at(5999);assert(app.state.completionCountdown);
    app.handleWsMessage({type:'transcript',step_index:0,attempt_id:7,text:'background talk',full_text:'done background talk'});
    assert(app.state.completionCountdown);
    clock.at(6000);assert.equal(app.state.completionCountdown,null);
  });
  assert.equal(await result,true);
});
test('Continue cancels the timer, preserves recording, and sends the correct generation',async()=>{
  const {app}=setup();let result;
  withClock(clock=>{
    result=app.waitForCompletionCountdown(message);
    app.continueRecording();clock.at(7000);
  });
  assert.equal(await result,false);assert(app.state.recording);
  const sent=JSON.parse(app.state.ws.lastSent);
  assert.equal(sent.type,'continue_recording');assert.equal(sent.review_generation,2);
  assert.equal(app.state.cancelledCompletionGeneration,2);
  await app.handleAutoAction(message);
  assert.equal(app.state.completionCountdown,null);
});
test('Duplicate complete cannot extend an existing deadline',async()=>{
  const {app}=setup();let first,duplicate;
  withClock(clock=>{
    first=app.waitForCompletionCountdown(message);
    const deadline=app.state.completionCountdown.deadline;
    duplicate=app.waitForCompletionCountdown(message);
    assert.equal(app.state.completionCountdown.deadline,deadline);
    app.cancelCompletionCountdown();
  });
  assert.equal(await first,false);assert.equal(await duplicate,false);
});
test('Leaving the attempt makes the pending timer harmless',async()=>{
  const {app}=setup();let result;
  withClock(clock=>{
    result=app.waitForCompletionCountdown(message);
    app.state.currentAttemptId=8;clock.at(6000);
  });
  assert.equal(await result,false);
});
test('Manual stop cancels pending automatic completion',async()=>{
  const {app}=setup();let result;
  withClock(()=>{
    result=app.waitForCompletionCountdown(message);
    app.stopRecordingCapture();
  });
  assert.equal(await result,false);assert.equal(app.state.recording,false);
});
test('A late complete from a cancelled generation cannot start another countdown',async()=>{
  const {app}=setup();app.state.cancelledCompletionGeneration=2;
  await app.handleAutoAction(message);
  assert.equal(app.state.completionCountdown,null);
});
report();
