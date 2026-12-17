"""Offline integration tests (no real API key or Groq account required)."""
import json,os
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.main import app

t=TestClient(app)
w=h=30
walls=[[10 if x in (0,w-1) or y in (0,h-1) or (x==15 and 4<=y<=24) else 0 for x in range(w)] for y in range(h)]
forbidden=[[1 if x==5 and y==5 else 0 for x in range(w)] for y in range(h)]
indoor=[1 if (0<x<w-1 and 0<y<h-1 and walls[y][x]==0) else 0 for y in range(h) for x in range(w)]
p={'map':{'width':w,'height':h,'wall_map':walls,'forbidden':forbidden},'indoor':indoor,'aps':[],'clients':[],'total_ap':5}
assert t.get('/api/health').json()['version']=='5.0'
assert t.post('/api/recommend',json=p).status_code==503
r=t.post('/api/map-state',json=p)
assert r.status_code==200,r.text
state=r.json()
assert state['map']['width']==30 and state['spatial_tiles']['grid']=='10x10'
assert state['wall_runs']['segments'] and state['legal_candidates']
assert all(walls[a['y']][a['x']]==0 and not forbidden[a['y']][a['x']] for a in state['legal_candidates'])
assert len(state['legal_candidates']) <= 49

def fake_groq(messages,max_tokens,response_format=None):
    if response_format:
        schema=response_format['json_schema']
        assert schema['strict'] is True
        ids=schema['schema']['properties']['candidate_id']['enum']
        assert ids
        return json.dumps({'candidate_id':ids[0],'reason':'改善右側訊號並保留後續空間超過二十字會被截斷的測試文字', 'note':'避開牆壁'})
    return '目前未放 AP，室內覆蓋不足。'

with patch.dict(os.environ,{'GROQ_API_KEY':'dummy'}):
 with patch('backend.main.call_groq',side_effect=fake_groq):
    r=t.post('/api/recommend',json=p)
    assert r.status_code==200,r.text
    data=r.json();a=data['recommendation']
    assert walls[a['y']][a['x']]==0 and forbidden[a['y']][a['x']]==0
    assert data['message'].startswith(f"位置:({a['x']}, {a['y']})\n理由:")
    assert all(len(line.split(':',1)[1])<=20 for line in data['message'].splitlines()[1:])
    assert data['method'].startswith('Groq LLM')
    assert 'coverage' in data['after_next']
    # Existing occupied AP will never be offered again.
    p2={**p,'aps':[{'x':a['x'],'y':a['y'],'power':20}]}
    r=t.post('/api/recommend',json=p2)
    assert r.status_code==200,r.text
    b=r.json()['recommendation'];assert (b['x'],b['y'])!=(a['x'],a['y'])
    # Full budget is a deterministic guard, no additional recommendation request.
    p3={**p,'total_ap':1,'aps':[{'x':a['x'],'y':a['y'],'power':20}]}
    r=t.post('/api/recommend',json=p3)
    assert r.status_code==200 and r.json()['status']=='budget_reached'
    # Free form chat still uses Groq, not a rules-only fallback.
    r=t.post('/api/chat',json={**p,'message':'牆壁在哪裡？'})
    assert r.status_code==200 and '覆蓋' in r.json()['reply']
    # Invalid response is rejected, never placed as a fallback algorithm choice.
    with patch('backend.main.call_groq',return_value=json.dumps({'candidate_id':'P999','reason':'x','note':'y'})):
        r=t.post('/api/recommend',json=p)
        assert r.status_code==422
print('All offline integration tests passed')
