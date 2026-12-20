"""Five-second / pause policy: provider stubs exercise races, not model accuracy."""
import asyncio
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app import main, claude_client as cc
from app.config import settings
from app.session import SessionState

@pytest.fixture
def shot(tmp_path, monkeypatch):
    monkeypatch.setattr(settings,'sessions_dir',str(tmp_path))
    monkeypatch.setattr(settings,'review_cooldown_s',0)
    monkeypatch.setattr(settings,'auto_complete_enabled',True)
    s=SessionState('countdown','Review a proposal')
    s.set_plan([cc.PlanStep('Review','Ask to review the proposal','','Ask for review')],False,None)
    s.start_new_attempt();s.recording_active=True
    s.add_recent_frame(0,b'frame')
    s.transcript.add('Please review the proposal',0,2)
    s.speech.observe(0,2,[{'end':32000}])
    s.speech.transcribed_through=2;s.speech.reliable_words=True
    return s

def complete():return cc.ReviewResult('The review was requested','complete','Done',False)

@pytest.mark.asyncio
async def test_periodic_evaluates_while_speaking_and_latches(shot,monkeypatch):
    out=[];calls=[]
    async def call(**kw):
        calls.append(kw)
        shot.speech.observe(2,4,[{'end':32000}])
        return complete()
    monkeypatch.setattr(cc,'request_review',call)
    await main._trigger_review(shot,out.append,'periodic')
    await main._trigger_review(shot,out.append,'periodic')
    actions=[m for m in out if m['type']=='auto_action']
    assert len(calls)==len(actions)==1
    assert actions[0]['countdown_seconds']==5
    assert shot.recording_active  # browser owns countdown then the existing save pipeline

@pytest.mark.asyncio
async def test_early_pause_bypasses_cooldown(shot,monkeypatch):
    out=[]
    monkeypatch.setattr(settings,'review_cooldown_s',100)
    shot.current_runtime().last_review_ts=main.time.time()
    shot.speech.observe(2,4,[])
    async def call(**kw):return complete()
    monkeypatch.setattr(cc,'request_review',call)
    await main._review_after_transcript(shot,out.append,0,shot.current_attempt_id)
    assert any(m.get('action')=='stop_and_complete' for m in out)

@pytest.mark.asyncio
async def test_continue_requires_new_words_and_rejects_old_generation(shot,monkeypatch):
    out=[];calls=[]
    async def call(**kw):calls.append(kw);return complete()
    monkeypatch.setattr(cc,'request_review',call)
    await main._trigger_review(shot,out.append,'periodic')
    rt=shot.current_runtime();generation=rt.review_generation
    assert main._continue_recording(shot,0,shot.current_attempt_id,generation)
    assert not main._continue_recording(shot,0,shot.current_attempt_id,generation)
    await main._trigger_review(shot,out.append,'periodic')
    assert len(calls)==1
    shot.transcript.add('And check the appendix',2,4)
    shot.speech.observe(2,4,[{'end':32000}])
    await main._trigger_review(shot,out.append,'periodic')
    assert len(calls)==2

@pytest.mark.asyncio
async def test_overlapping_requests_are_not_sent(shot,monkeypatch):
    started=asyncio.Event();finish=asyncio.Event();calls=[];out=[]
    async def call(**kw):
        calls.append(kw);started.set();await finish.wait();return complete()
    monkeypatch.setattr(cc,'request_review',call)
    task=asyncio.create_task(main._trigger_review(shot,out.append,'periodic'))
    await started.wait()
    await main._trigger_review(shot,out.append,'manual',force=True)
    finish.set();await task
    assert len(calls)==1

@pytest.mark.asyncio
async def test_five_second_scheduler_during_continuous_speech(shot,monkeypatch):
    monkeypatch.setattr(settings,'periodic_review_interval_s',.05)
    calls=[]
    async def call(**kw):calls.append(kw);return complete()
    monkeypatch.setattr(cc,'request_review',call)
    task=asyncio.create_task(main._periodic_review_loop(shot,lambda m:None))
    try:
        await asyncio.sleep(.25)
        assert len(calls)==1
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):await task

@pytest.mark.asyncio
async def test_unreliable_asr_does_not_invent_success(shot,monkeypatch):
    shot.transcript.reset();shot.transcript.add('random words',0,2,reliable=False)
    async def forbidden(**kw):raise AssertionError('No trusted evidence')
    monkeypatch.setattr(cc,'request_review',forbidden)
    await main._trigger_review(shot,lambda m:None,'periodic')

@pytest.mark.asyncio
async def test_accuracy_profile_filters_each_unreliable_segment(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from app import transcription as tr
    captured={}
    class Model:
        def transcribe(self,pcm,**kw):
            captured.update(kw)
            return [SimpleNamespace(text='Hello',avg_logprob=-.1,no_speech_prob=.01),
                    SimpleNamespace(text='Imaginary background sentence',avg_logprob=-3,no_speech_prob=.9)],SimpleNamespace(language='en')
    async def get():return Model()
    monkeypatch.setattr(tr,'get_model',get)
    monkeypatch.setattr(tr,'_decode_to_pcm',lambda raw:np.ones(16000,dtype=np.float32)*.1)
    monkeypatch.setattr(settings,'whisper_language','en')
    monkeypatch.setattr(settings,'whisper_beam_size',5)
    result=await tr.transcribe_chunk(b'fixture',0,1,tr.TranscriptState())
    assert result.text=='Hello' and result.reliable
    assert captured['language']=='en' and captured['task']=='transcribe'
    assert captured['beam_size']==5
    assert captured['vad_parameters']['min_speech_duration_ms']==80

def test_continue_wire_protocol_reopens_same_attempt(client,monkeypatch):
    from app.session import manager
    async def call(**kw):return complete()
    monkeypatch.setattr(cc,'request_review',call)
    sid=client.post('/api/session',json={'topic':'Review a proposal'}).json()['session_id']
    with client.websocket_connect('/ws/session/'+sid) as ws:
        ws.receive_json()
        ws.send_json({'type':'recording_state','active':True,'start_request_id':10})
        started=ws.receive_json();ai=started['attempt_id']
        ws.send_json({'type':'capture_started','step_index':0,'attempt_id':ai,'start_request_id':10})
        assert ws.receive_json()['type']=='recording_confirmed'
        session=manager.get(sid)
        session.add_recent_frame(0,b'frame')
        session.transcript.add('Please review the proposal',0,2)
        session.speech.observe(0,2,[{'end':32000}])
        session.speech.reliable_words=True;session.speech.transcribed_through=2
        ws.send_json({'type':'request_review'})
        action=None
        for _ in range(4):
            msg=ws.receive_json()
            if msg['type']=='auto_action':action=msg;break
        assert action and action['countdown_seconds']==5
        ws.send_json({'type':'continue_recording','step_index':0,'attempt_id':ai,
                      'review_generation':action['review_generation']})
        ack=ws.receive_json()
        assert ack['type']=='continue_ack'
        assert ack['review_generation']>action['review_generation']
        assert session.recording_active and not session.current_runtime().auto_action_sent

from test_integration import client

@pytest.mark.asyncio
async def test_duplicate_overlap_keeps_prior_reliable_words_for_pause(shot,monkeypatch):
    calls=[]
    async def duplicate(*args):return None
    async def call(**kw):
        calls.append(kw)
        return cc.ReviewResult('Need more','incomplete','Continue',False)
    monkeypatch.setattr(main.transcription,'transcribe_chunk',duplicate)
    monkeypatch.setattr(cc,'request_review',call)
    shot.speech.observe(2,4,[{'end':32000}]);shot.speech.observe(4,6,[])
    task=asyncio.create_task(main._audio_consumer(shot,lambda m:None))
    try:
        shot.transcription_queue.put_nowait((b'duplicate',2,4,0,shot.current_attempt_id))
        await asyncio.sleep(.05)
        assert shot.speech.reliable_words
        assert shot.speech.transcribed_through==4
        assert len(calls)==1
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):await task
