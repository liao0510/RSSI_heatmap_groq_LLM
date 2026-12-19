"""v7 offline chat/map tests. No Groq credentials needed."""
import os,json
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from backend.main import app,parse_explicit_aps,is_multi_ap_request,rectangles_for_values
import numpy as np

t=TestClient(app)
base=Path(__file__).resolve().parents[1]
m=json.loads((base/'assets/example1.json').read_text('utf-8'))
w,h=m['width'],m['height']
indoor=[1 if m['wall_map'][y][x]==0 and 0<x<w-1 and 0<y<h-1 else 0 for y in range(h) for x in range(w)]
p={'map':m,'indoor':indoor,'aps':[],'clients':[],'total_ap':5}
assert parse_explicit_aps('目前AP1:(51,35)、AP2(21,35)')==[{'x':51,'y':35},{'x':21,'y':35}]
assert is_multi_ap_request('目前AP1:(51,35)、AP2(21,35)幫我分析剩餘三個AP的位置要放哪裡')
assert not is_multi_ap_request('請問目前平均 RSSI？')
assert all(m['wall_map'][y][x]==0 for x,y in [(51,35),(21,35)])

for title,grid in [('walls',np.array(m['wall_map'])),('forbidden',np.array(m['forbidden'])),('indoor',np.array(indoor).reshape(h,w))]:
    expected=grid if title!='indoor' else np.where(grid==1,1,0)
    rects=rectangles_for_values(grid,lambda v:v!=0 if title!='indoor' else v==1)
    restored=np.zeros_like(grid)
    for x0,y0,x1,y1,v in rects:restored[y0:y1+1,x0:x1+1]=v
    assert np.array_equal(expected,restored),title

observed={}
def fake_groq(msgs,max_tokens,response_format=None):
    report=json.loads(msgs[1]['content'][msgs[1]['content'].find('{'):])
    observed['report']=report
    assert 'complete_layout' in report
    assert report['complete_layout']['walls_rect']
    assert report['map_state']['candidates']
    assert report['map_state']['aps']==[[51,35],[21,35]]
    assert report['map_state']['budget']==[5,2,3]
    if response_format:
        assert response_format['json_schema']['strict']
        ids=response_format['json_schema']['schema']['properties']['plan']['items']['properties']['candidate_id']['enum']
        assert len(ids)>=3
        return json.dumps({'plan':[{'candidate_id':id,'reason':'不同區域部署','note':'避免重複覆蓋'} for id in ids[:3]]})
    return '已檢視完整地圖。'

with patch.dict(os.environ,{'GROQ_API_KEY':'dummy'}):
    with patch('backend.main.call_groq',side_effect=fake_groq):
        r=t.post('/api/chat',json={**p,'message':'目前AP1:(51,35)、AP2(21,35)幫我分析剩餘三個AP的位置要放哪裡'})
        assert r.status_code==200,r.text
        j=r.json();assert j['mode']=='multi_ap_plan' and len(j['plan'])==3,j
        assert j['map_layout_complete'] and j['candidates_included']
        assert len(set((a['x'],a['y']) for a in j['plan']))==3
        assert 'AP3\n位置:' in j['reply'] and 'AP4\n位置:' in j['reply'] and 'AP5\n位置:' in j['reply']
        assert not any((a['x'],a['y']) in [(51,35),(21,35)] for a in j['plan'])
        assert all(m['wall_map'][a['y']][a['x']]==0 and not m['forbidden'][a['y']][a['x']] for a in j['plan'])
        r=t.post('/api/chat',json={**p,'aps':[{'x':51,'y':35},{'x':21,'y':35}], 'message':'幫我推薦剩餘三顆AP位置'})
        assert r.status_code==200 and len(r.json()['plan'])==3,r.text
        r=t.post('/api/chat',json={**p,'aps':[{'x':51,'y':35},{'x':21,'y':35}], 'message':'右上角有什麼牆？'})
        assert r.status_code==200 and r.json()['map_layout_complete']
    with patch('backend.main.call_groq',return_value=json.dumps({'plan':[{'candidate_id':'P01','reason':'ok','note':'ok'}]*3})):
        r=t.post('/api/chat',json={**p,'message':'目前AP1:(51,35)、AP2(21,35)幫我分析剩餘三個AP的位置要放哪裡'})
        assert r.status_code==502,r.text
print('v7 map+multi AP tests passed; walls rectangles:',len(observed['report']['complete_layout']['walls_rect']))
