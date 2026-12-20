"""Mock HTTPS only: no real key, paid request, or Whisper download."""
import io,json,sys,urllib.error,wave
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
from app import groq_asr as g, transcription as t
from app.config import settings
from app.session import SessionState
from app.claude_client import PlanStep

@pytest.fixture(autouse=True)
def cloud(monkeypatch):
    for name,value in [('asr_provider','groq'),('groq_api_key','fake-test-key'),('groq_model','whisper-large-v3'),('groq_max_calls_per_session',60),('groq_timeout_s',20),('whisper_language','en'),('whisper_initial_prompt',None)]:
        monkeypatch.setattr(settings,name,value)
    def forbidden():raise AssertionError('local model must not load')
    monkeypatch.setattr(t,'get_model',forbidden)

def payload():return {'language':'en','segments':[{'text':'Take a break.','avg_logprob':-.3,'no_speech_prob':.01,'compression_ratio':1}]}
def mock(monkeypatch,data=None,calls=None):
    def send(req,timeout):
        if calls is not None:calls.append((req,timeout))
        return io.BytesIO(json.dumps(payload() if data is None else data).encode())
    monkeypatch.setattr(g.urllib.request,'urlopen',send)

def pcm():return np.ones(32000,dtype=np.float32)*.1

@pytest.mark.asyncio
async def test_cloud_without_local_model_and_correct_wav(monkeypatch):
    calls=[];mock(monkeypatch,calls=calls);s=t.TranscriptState()
    seg=await t.transcribe_chunk(pcm(),0,2,s)
    assert seg.text=='Take a break.' and seg.reliable
    req,timeout=calls[0];assert req.full_url==g.ENDPOINT and timeout==20
    assert req.headers['Authorization']=='Bearer fake-test-key'
    assert req.get_header('User-agent')=='GroqWhisperCheck/2.0'
    assert b'whisper-large-v3' in req.data and b'verbose_json' in req.data
    assert b'name="language"\r\n\r\nen' in req.data
    start=req.data.index(b'RIFF');end=req.data.index(b'\r\n--filming-',start)
    with wave.open(io.BytesIO(req.data[start:end]),'rb') as f:
        assert (f.getframerate(),f.getnchannels(),f.getnframes())==(16000,1,32000)
    assert s.groq_budget.calls==1

@pytest.mark.asyncio
async def test_rolling_context_replaces_and_duplicate_packet_not_billed(monkeypatch):
    calls=[];mock(monkeypatch,calls=calls);s=t.TranscriptState()
    for start in [0,2,4]:await t.transcribe_chunk(pcm(),start,start+2,s)
    assert s.full_text()=='Take a break.' and len(s.segments)==1 and s.segments[0].end_ts==6
    await t.transcribe_chunk(pcm(),4,6,s);assert len(calls)==3

@pytest.mark.asyncio
async def test_missing_key_no_request(monkeypatch):
    monkeypatch.setattr(settings,'groq_api_key',None)
    def forbidden(*a,**kw):raise AssertionError('no request allowed')
    monkeypatch.setattr(g.urllib.request,'urlopen',forbidden)
    with pytest.raises(t.TranscriptionUnavailable,match='GROQ_API_KEY is missing'):
        await t.transcribe_chunk(pcm(),0,2,t.TranscriptState())

@pytest.mark.parametrize('status',[401,403,429,500])
def test_errors_sanitized_and_no_retries(monkeypatch,status):
    calls=[];b=g.GroqBudget()
    def fail(*a,**kw):
        calls.append(1);raise urllib.error.HTTPError(g.ENDPOINT,status,'PRIVATE fake-test-key',{'Retry-After':'2'},io.BytesIO(b'PRIVATE'))
    monkeypatch.setattr(g.urllib.request,'urlopen',fail)
    for _ in range(2):
        with pytest.raises(g.GroqUnavailable) as e:g.transcribe_pcm(pcm(),b,'en')
        assert 'PRIVATE' not in str(e.value) and 'fake-test-key' not in str(e.value)
    assert calls==[1] and b.calls==1

@pytest.mark.parametrize('error',[TimeoutError('PRIVATE'),urllib.error.URLError('PRIVATE')])
def test_network_failure_no_retry_or_secret(monkeypatch,error):
    calls=[]
    def fail(*a,**kw):calls.append(1);raise error
    monkeypatch.setattr(g.urllib.request,'urlopen',fail);b=g.GroqBudget()
    with pytest.raises(g.GroqUnavailable) as e:g.transcribe_pcm(pcm(),b)
    assert 'PRIVATE' not in str(e.value) and calls==[1] and b.calls==1

@pytest.mark.parametrize('data',[{'text':'invented words'},[],{'segments':None}])
def test_invalid_response_rejected(monkeypatch,data):
    mock(monkeypatch,data)
    with pytest.raises(g.GroqUnavailable):g.transcribe_pcm(pcm(),g.GroqBudget())

def test_bad_metadata_excluded_even_beside_good_words(monkeypatch):
    d=payload();d['segments'] += [{'text':'bad words','avg_logprob':-4,'no_speech_prob':.99,'compression_ratio':5},{'text':'NaN words','avg_logprob':float('nan'),'no_speech_prob':0,'compression_ratio':1}]
    mock(monkeypatch,d);text,lang,valid=g.transcribe_pcm(pcm(),g.GroqBudget())
    assert text=='Take a break.' and valid

def test_budget_shared_across_attempts_retries_and_steps(monkeypatch,tmp_path):
    monkeypatch.setattr(settings,'sessions_dir',str(tmp_path));monkeypatch.setattr(settings,'groq_max_calls_per_session',1)
    s=SessionState('cloud-test','topic');s.set_plan([PlanStep('a','b','c','d'),PlanStep('e','f','g','h')],False,None)
    b=s.transcript.groq_budget;b.reserve();s.start_new_attempt();assert s.transcript.groq_budget is b
    s.retry_step();assert s.transcript.groq_budget is b
    s.steps_runtime[0].completed=True;s.advance_step();assert s.transcript.groq_budget is b
    with pytest.raises(g.GroqUnavailable,match='limit'):s.transcript.groq_budget.reserve()

def test_atomic_budget_reservation(monkeypatch):
    monkeypatch.setattr(settings,'groq_max_calls_per_session',3);b=g.GroqBudget()
    def reserve(_):
        try:b.reserve();return 1
        except g.GroqUnavailable:return 0
    with ThreadPoolExecutor(max_workers=8) as pool:assert sum(pool.map(reserve,range(20)))==3
    assert b.calls==3

@pytest.mark.asyncio
async def test_stale_result_only_updates_abandoned_transcript(monkeypatch,tmp_path):
    monkeypatch.setattr(settings,'sessions_dir',str(tmp_path));s=SessionState('late','topic');s.set_plan([PlanStep('a','b','c','d')],False,None)
    s.start_new_attempt();old=s.transcript
    def response(*a,**kw):s.start_new_attempt();return 'old words','en',True
    monkeypatch.setattr(t,'transcribe_pcm',response)
    await t.transcribe_chunk(pcm(),0,2,old)
    assert old.full_text()=='old words' and not s.transcript.full_text()
    assert s.transcript.groq_budget is old.groq_budget

@pytest.mark.asyncio
async def test_local_provider_unchanged(monkeypatch):
    monkeypatch.setattr(settings,'asr_provider','local');calls=[]
    async def local():
        calls.append(1);return SimpleNamespace(transcribe=lambda *a,**kw:([SimpleNamespace(text='Local words')],SimpleNamespace(language='en')))
    monkeypatch.setattr(t,'get_model',local)
    def forbidden(*a,**kw):raise AssertionError('Groq must not be used')
    monkeypatch.setattr(g.urllib.request,'urlopen',forbidden)
    result=await t.transcribe_chunk(pcm(),0,2,t.TranscriptState());assert result.text=='Local words' and calls==[1]

@pytest.mark.asyncio
async def test_unknown_provider_does_not_fall_back(monkeypatch):
    monkeypatch.setattr(settings,'asr_provider','invalid')
    with pytest.raises(t.TranscriptionUnavailable,match='ASR_PROVIDER'):
        await t.transcribe_chunk(pcm(),0,2,t.TranscriptState())

def test_key_hidden_from_settings_repr():
    assert 'fake-test-key' not in repr(settings)

def test_oversized_window_not_submitted_or_reserved(monkeypatch):
    calls=[];mock(monkeypatch,calls=calls);b=g.GroqBudget()
    with pytest.raises(g.GroqUnavailable):g.transcribe_pcm(np.zeros(15*16000,dtype=np.float32),b)
    assert not calls and b.calls==0

@pytest.mark.asyncio
async def test_real_local_vad_silence_does_not_upload_to_groq(monkeypatch,tmp_path):
    import asyncio
    from app import main
    monkeypatch.setattr(settings,'sessions_dir',str(tmp_path))
    def forbidden(*a,**kw):raise AssertionError('silence must not be uploaded')
    monkeypatch.setattr(g.urllib.request,'urlopen',forbidden)
    s=SessionState('silent-test','topic');s.set_plan([PlanStep('a','b','c','d')],False,None)
    s.start_new_attempt();s.recording_active=True;messages=[]
    task=asyncio.create_task(main._audio_intake_consumer(s,messages.append))
    try:
        s.audio_queue.put_nowait((np.zeros(32000,dtype=np.float32),0,2,0,s.current_attempt_id))
        for _ in range(100):
            if s.speech.audio_through>=2:break
            await asyncio.sleep(.01)
        assert s.speech.audio_through==2 and s.transcription_queue.qsize()==0
        assert s.groq_budget.calls==0
    finally:
        task.cancel();await asyncio.gather(task,return_exceptions=True)
