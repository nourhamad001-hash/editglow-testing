"""Shot-flow logic with provider stubs; actual bundled VAD noise checks.
No microphone, real Whisper weights, paid provider or semantic accuracy claim.
"""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from app import main, activity, claude_client as cc
from app.config import settings
from app.session import SessionState

@pytest.fixture
def shot(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'sessions_dir', str(tmp_path))
    monkeypatch.setattr(settings, 'anthropic_api_key', None)
    monkeypatch.setattr(settings, 'review_cooldown_s', 0)
    monkeypatch.setattr(settings, 'speech_pause_seconds', 2)
    monkeypatch.setattr(settings, 'auto_complete_enabled', True)
    s=SessionState('shot-test', 'any topic')
    s.set_plan([cc.PlanStep('One task', 'Invite a break', '', 'Invite a break')], False, None)
    s.start_new_attempt(); s.recording_active=True
    return s

def ready(s):
    s.add_recent_frame(1,b"stub-frame")
    s.transcript.add("Let's take a break", 1, 2)
    s.speech.observe(1, 2, [{'end':16000}])
    s.speech.observe(2, 5, [])
    s.speech.transcribed_through=2; s.speech.reliable_words=True

def verdict(status='complete', **kwargs):
    return cc.ReviewResult('Observed goal', status, 'Done', False, **kwargs)

@pytest.mark.parametrize('missing', ['speech','words','pause','asr','detector'])
def test_speech_needs_all_evidence(shot, missing):
    ready(shot)
    if missing=='speech': shot.speech.speech_version=0
    if missing=='words': shot.speech.reliable_words=False
    if missing=='pause': shot.speech.audio_through=2.5
    if missing=='asr': shot.speech.transcribed_through=1
    if missing=='detector': shot.speech.unavailable=True
    assert not main._pause_ready(shot)

@pytest.mark.asyncio
async def test_pause_requests_once_and_completes_without_literal_match(shot, monkeypatch):
    ready(shot); messages=[]; calls=[]
    async def call(**kw): calls.append(kw); return verdict()
    monkeypatch.setattr(cc,'request_review',call)
    await main._review_after_transcript(shot,messages.append,0,shot.current_attempt_id)
    await main._review_after_transcript(shot,messages.append,0,shot.current_attempt_id)
    assert len(calls)==1
    assert calls[0]['transcript_excerpt']=="Let's take a break"
    assert [m['action'] for m in messages if m['type']=='auto_action']==['stop_and_complete']

@pytest.mark.asyncio
async def test_speech_resuming_during_review_keeps_complete_verdict(shot,monkeypatch):
    ready(shot); messages=[]
    async def call(**kw):
        shot.speech.observe(5,6,[{'end':16000}]); return verdict()
    monkeypatch.setattr(cc,'request_review',call)
    await main._trigger_review(shot,messages.append,'speech_pause')
    assert any(m.get('action') == 'stop_and_complete' for m in messages)
    assert shot.recording_active

@pytest.mark.asyncio
async def test_silent_visual_can_complete_without_speech(shot,monkeypatch):
    shot.current_step().evaluation_mode='visual';shot.add_recent_frame(1,b'frame')
    messages=[]
    async def call(**kw): return verdict()
    monkeypatch.setattr(cc,'request_review',call)
    await main._trigger_review(shot,messages.append,'periodic')
    assert any(m.get('action')=='stop_and_complete' for m in messages)

@pytest.mark.asyncio
async def test_no_speech_review_mid_sentence_or_due_to_camera_change(shot,monkeypatch):
    shot.add_recent_frame(1,b'frame'); shot.transcript.add('Partial words',1,2)
    async def forbidden(**kw): raise AssertionError('must wait for endpoint')
    monkeypatch.setattr(cc,'request_review',forbidden)
    await main._trigger_review(shot,lambda m:None,'visual_change')
    await main._trigger_review(shot,lambda m:None,'periodic')

@pytest.mark.asyncio
@pytest.mark.parametrize('status',['uncertain','incomplete'])
async def test_wait_keeps_recording(shot,monkeypatch,status):
    ready(shot);messages=[]
    async def call(**kw): return verdict(status)
    monkeypatch.setattr(cc,'request_review',call)
    await main._trigger_review(shot,messages.append,'speech_pause')
    assert shot.recording_active and not any(m['type']=='auto_action' for m in messages)

@pytest.mark.asyncio
async def test_retry_stops_only_with_evidence_and_blocks_completion_until_retry(shot,monkeypatch):
    ready(shot);messages=[]
    async def call(**kw):
        return verdict('retry',retry_reason='The requested red prop was replaced with blue.',
                       raw={'criterion_failed':'Show the requested red prop','evidence':'Only blue prop visible'})
    monkeypatch.setattr(cc,'request_review',call)
    await main._trigger_review(shot,messages.append,'speech_pause')
    assert messages[-1]['action']=='stop_and_retry'
    assert shot.complete_step(0,shot.current_attempt_id,manual_override=True)==(False,'retry_required')
    shot.retry_step()
    assert not shot.current_runtime().retry_required
    assert not shot.recording_active and not shot.transcript.segments
    shot.current_runtime().retry_required=True
    shot.start_new_attempt()
    assert not shot.current_runtime().retry_required

@pytest.mark.asyncio
@pytest.mark.parametrize('kind',['no_evidence','mock','error','confirmation'])
async def test_retry_unsafe_decisions_never_stop(shot,kind):
    ready(shot);messages=[]
    r=verdict('retry',retry_reason='Try again',raw={'criterion_failed':'required','evidence':'observed'})
    if kind=='no_evidence':r.raw={}
    if kind=='mock':r.mocked=True
    if kind=='error':r.error='timeout'
    if kind=='confirmation':r.needs_confirmation=True
    await main._maybe_auto_complete(shot,shot.current_runtime(),0,shot.current_attempt_id,r,messages.append)
    assert not messages and not shot.current_runtime().retry_required

@pytest.mark.parametrize('kind',['silence','noise','tone'])
def test_real_bundled_vad_rejects_non_speech(kind):
    pcm=np.zeros(32000,dtype=np.float32)
    if kind=='noise':pcm=np.random.default_rng(6).normal(0,.03,32000).astype(np.float32)
    if kind=='tone':pcm=(.1*np.sin(2*np.pi*300*np.arange(32000)/16000)).astype(np.float32)
    assert activity.speech_regions(pcm)==[]

@pytest.mark.asyncio
async def test_intake_and_asr_wait_for_pause_and_do_not_transcribe_silence(shot,monkeypatch):
    shot.add_recent_frame(1,b"frame")
    messages=[];reviews=[];asr_calls=[]
    monkeypatch.setattr(main.transcription,'_decode_to_pcm',lambda raw: np.ones(32000,dtype=np.float32) if raw==b'voice' else np.zeros(32000,dtype=np.float32))
    monkeypatch.setattr(activity,'speech_regions',lambda pcm:[{'end':16000}] if pcm.any() else [])
    async def asr(pcm,start,end,state):
        asr_calls.append((start,end));return state.add('Invite a break',start,end)
    async def call(**kw):reviews.append(kw);return verdict('uncertain')
    monkeypatch.setattr(main.transcription,'transcribe_chunk',asr)
    monkeypatch.setattr(cc,'request_review',call)
    tasks=[asyncio.create_task(main._audio_intake_consumer(shot,messages.append)),asyncio.create_task(main._audio_consumer(shot,messages.append))]
    try:
        shot.audio_queue.put_nowait((b'voice',1,3,0,shot.current_attempt_id))
        await asyncio.sleep(.05)
        assert asr_calls==[(1,3)] and not reviews
        shot.audio_queue.put_nowait((b'silence',3,5,0,shot.current_attempt_id))
        for _ in range(50):
            if reviews:break
            await asyncio.sleep(.01)
        assert len(reviews)==1 and len(asr_calls)==1
    finally:
        for t in tasks:t.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)

@pytest.mark.asyncio
async def test_parser_retry_without_evidence_is_uncertain(monkeypatch):
    monkeypatch.setattr(settings,'anthropic_api_key','not-real');monkeypatch.setattr(settings,'claude_mock',False)
    client=SimpleNamespace(messages=SimpleNamespace(create=lambda **kw:SimpleNamespace(content=[SimpleNamespace(type='text',text=json.dumps({'status':'retry','retry_reason':'Try again'}))])))
    monkeypatch.setattr(cc,'_get_client',lambda:client)
    r=await cc.request_review(topic='topic',step=cc.PlanStep('a','b','c','d'),frames=[],transcript_excerpt='words',quality_summary={},previous_feedback=None)
    assert r.status=='uncertain'


def test_mode_and_verbatim_survive_recovery(shot):
    shot.current_step().evaluation_mode='visual'
    shot.current_step().verbatim=True
    shot._save_meta()
    recovered=SessionState.load_from_meta(shot.id)
    assert recovered.current_step().evaluation_mode=='visual'
    assert recovered.current_step().verbatim is True
    assert recovered.to_public_dict()['plan'][0]['evaluation_mode']=='visual'

@pytest.mark.asyncio
async def test_visual_change_during_review_discards_old_decision(shot,monkeypatch):
    shot.current_step().evaluation_mode='visual';shot.add_recent_frame(1,b'frame');messages=[]
    async def call(**kw):shot.visual_revision+=1;return verdict()
    monkeypatch.setattr(cc,'request_review',call)
    await main._trigger_review(shot,messages.append,'visual_change')
    assert not any(m['type']=='auto_action' for m in messages)


def test_face_required_shot_needs_camera_evidence(shot):
    ready(shot);shot.recent_frames.clear()
    assert not main._pause_ready(shot)
    shot.current_step().requires_face=False
    assert main._shot_ready(shot)
