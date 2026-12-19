"""Offline end-to-end quality regression; actual Groq calls are mocked."""
from pathlib import Path
import os,json,time
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.main import app,full_map_layout,prepare,Payload,rectangles_for_values,make_anchors,map_context
import numpy as np

root=Path(__file__).resolve().parents[1]
m=json.loads((root/'assets/example1.json').read_text('utf8'))
w,h=m['width'],m['height']
indoor=[int(m['wall_map'][y][x]==0 and 0<x<w-1 and 0<y<h-1) for y in range(h) for x in range(w)]
p={'map':m,'aps':[{'x':51,'y':35},{'x':21,'y':35}], 'clients':[], 'indoor':indoor,'total_ap':5}
t=TestClient(app)
assert t.get('/api/health').json()['version']=='8.0'
start=time.perf_counter()
state=t.post('/api/chat-map-state',json=p)
assert state.status_code==200,state.text
report=state.json()
assert report['map_state']['budget']==[5,2,3]
assert report['map_state']['aps']==[[51,35],[21,35]]
assert len(report['map_state']['candidates'])>36
assert len(set(x[2] for x in report['map_state']['candidates']))>10
assert all(len(x)==5 for x in report['map_state']['candidates'])
# lossless wall bitmap via rectangles
restored=np.zeros((h,w),dtype=int)
for x0,y0,x1,y1,v in report['complete_layout']['walls_rect']:
    restored[y0:y1+1,x0:x1+1]=v
assert np.array_equal(restored,np.asarray(m['wall_map']))
print('map prepare',round(time.perf_counter()-start,2),'sec; candidates',len(report['map_state']['candidates']))

calls=[]
def fake_groq(messages,max_tokens,response_format=None):
    assert response_format is not None
    data=json.loads(messages[1]['content'].split('\n',1)[1])
    assert data['map_state']['aps']==[[51,35],[21,35]]
    assert data['complete_layout']['walls_rect']
    cs=data['map_state']['candidates']
    assert len(cs)>36
    calls.append(messages)
    # Simulate planning from marginal signal metrics instead of arbitrary grid centers.
    ranks=sorted(cs,key=lambda a:(a[3],a[4]),reverse=True)
    selected=[]
    for c in ranks:
        if all((c[1]-d[1])**2+(c[2]-d[2])**2>=500 for d in selected):selected.append(c)
        if len(selected)==3:break
    if len(messages)>3:  # simulated LLM self-correction after quality feedback
        selected[-1]=next(c for c in cs if c[0]=='P027')
    return json.dumps({'plan':[{'candidate_id':c[0],'reason':'分散未覆蓋區域','note':'避開已放AP'} for c in selected]},ensure_ascii=False)

with patch.dict(os.environ,{'GROQ_API_KEY':'test'}):
 with patch('backend.main.call_groq',side_effect=fake_groq):
    start=time.perf_counter()
    r=t.post('/api/chat',json={**p,'aps':[],'message':'目前AP1:(51,35)、AP2:(21,35)，幫我分析剩餘的3個AP要放在哪裡'})
    assert r.status_code==200,r.text
    result=r.json()
    assert result['mode']=='multi_ap_plan' and result['map_layout_complete'] and result['quality_checked']
    assert len(result['plan'])==3
    assert all(('AP'+str(k)) in result['reply'] for k in (3,4,5))
    assert all((a['x'],a['y']) not in {(51,35),(21,35)} for a in result['plan'])
    assert all(m['wall_map'][a['y']][a['x']]==0 for a in result['plan'])
    print('full planning request',round(time.perf_counter()-start,2),'sec',result['plan'])
    print('joint evaluation',result['evaluation'])

print('v8 offline integration passed')
