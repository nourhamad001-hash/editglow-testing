"""Local deployment checks. Shows capability booleans, never secret values."""
import json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reelforge.readiness import capabilities
try:
    result=capabilities()
    result['cookie_secure']=os.environ.get('REELFORGE_COOKIE_SECURE','1')!='0'
    result['email_verification_required']=os.environ.get('REELFORGE_ALLOW_UNVERIFIED','0')!='1'
    result['public_https_url']=os.environ.get('REELFORGE_PUBLIC_URL','').startswith('https://')
    result['paddle_live_environment']=os.environ.get('PADDLE_ENV','sandbox')=='production'
    result['haiku_selected']=os.environ.get('REELFORGE_LLM_MODEL')=='claude-haiku-5-5'
    print(json.dumps(result,indent=2))
    print('Configuration checks only. Verify real email, speech, payments and renders separately.')
except Exception as e:
    print('Readiness check failed:',type(e).__name__)
    sys.exit(1)
