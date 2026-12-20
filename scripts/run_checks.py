"""Run tests in separate processes so standalone test servers do not collide.
Quick: python scripts/run_checks.py
Full:  python scripts/run_checks.py --full (local speech/TTS models and test clips required).

The quick run also covers every Phase-2 feature (music controls, Editor B-roll Bank integration,
Carousel Bank and creation, phone QR pairing, Split Screen) plus the cross-feature end-to-end flow
check and the strengthened movement-detection calibration tests -- none of these need test/raw.mp4
or the TTS models, only ffmpeg and a real (but disposable) local server, so they are not gated
behind --full."""
import argparse,os,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FULL=('test_privacy.py','test_face_rule.py','test_higgsfield.py','test_director.py','test_hooks.py',
      'test_accounts.py','test_security.py','test_smoke.py','test_editor.py','test_features.py',
      'test_smooth.py','test_speed.py','test_voice_edit.py','test_cleanup.py')
# Standalone scripts (not unittest-discoverable), same invocation style as FULL, but needing only
# ffmpeg and a disposable local server -- no test/raw.mp4, no TTS models, so always run.
PHASE2=('test_filming.py','test_music_controls.py','test_music_endpoints.py','test_editor_bank.py',
        'test_carousel.py','test_pairing.py','test_splitscreen.py','test_e2e_flows.py')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--full',action='store_true');p.add_argument('--timeout',type=int,default=900)
    a=p.parse_args();os.chdir(ROOT);sys.path.insert(0,str(ROOT))
    if a.full:
        missing=[]
        if not (ROOT/'test/raw.mp4').is_file():missing.append('test/raw.mp4')
        from reelforge import transcribe
        english=Path(transcribe.model_dir())
        for name in ('encoder.int8.onnx','decoder.int8.onnx','joiner.int8.onnx','tokens.txt'):
            if not (english/name).is_file():missing.append(str(english/name))
        if missing:
            print('Full suite NOT RUN. Missing fixtures:\n'+'\n'.join(' - '+x for x in missing))
            print('Download the existing English model with fetch_models.sh. See test/make_test.py for its separate TTS-model requirements.')
            return 2
    commands=[[sys.executable,'-m','unittest','discover','-s','tests','-p',pattern,'-v']
              for pattern in ('test_improvements.py','test_readiness.py','test_payment_regressions.py','test_snap_detection.py')]
    commands += [[sys.executable,'tests/'+f] for f in PHASE2]
    if a.full:commands += [[sys.executable,'tests/'+f] for f in FULL]
    # Avoid exposing or spending real credentials during tests, including from mounted secrets.
    sys.path.insert(0,str(ROOT))
    from reelforge.config import NAMES
    env={k:v for k,v in os.environ.items() if k not in NAMES and not k.startswith(('SMTP_','PADDLE_','GOOGLE_','MICROSOFT_','REELFORGE_','HIGGSFIELD_'))}
    with tempfile.TemporaryDirectory(prefix='editglow-tests-') as tmp:
        env.update(REELFORGE_SECRETS_FILE=tmp+'/no-secrets.env',REELFORGE_DATA=tmp+'/data',REELFORGE_CLEANUP='0',PYTHONPATH=str(ROOT))
        failed=[]
        for cmd in commands:
            print('\nRunning: '+' '.join(cmd),flush=True)
            try:
                code=subprocess.run(cmd,env=env,cwd=ROOT,timeout=a.timeout).returncode
            except subprocess.TimeoutExpired:
                print('TIMEOUT');code=124
            if code:failed.append(cmd[-2:] if '-v' in cmd else cmd[-1])
        print('\nResult:', 'PASS' if not failed else 'FAIL '+repr(failed))
        return int(bool(failed))
if __name__=='__main__':sys.exit(main())
