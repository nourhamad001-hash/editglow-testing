"""Static save-stage diagnostics, no real camera or provider call."""
import json
import logging
from test_integration import client


def test_save_stages_are_logged_without_untrusted_content(client, caplog):
    caplog.set_level(logging.INFO,logger='filming_assistant.main')
    sid=client.post('/api/session',json={'topic':'local test'}).json()['session_id']
    with client.websocket_connect('/ws/session/'+sid) as ws:
        ws.receive_json()
        ws.send_text(json.dumps({'type':'client_save_status','step_index':0,'attempt_id':0,
                                 'stage':'capture_stopping','reason':'PRIVATE_NOT_FOR_LOG'}))
        ws.send_text(json.dumps({'type':'client_save_status','step_index':0,'attempt_id':0,
                                 'stage':'PRIVATE_NOT_FOR_LOG'}))
        ws.send_text(json.dumps({'type':'client_save_status','step_index':0,'attempt_id':99,
                                 'stage':'upload_failed'}))
        ws.send_text(json.dumps({'type':'ping'}))
        assert ws.receive_json()['type']=='pong'
    messages=[record.message for record in caplog.records if 'phone-save' in record.message]
    assert len(messages)==1
    assert 'stage=capture_stopping' in messages[0]
    assert 'PRIVATE_NOT_FOR_LOG' not in ''.join(messages)
