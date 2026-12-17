"""Groq LLM chooses AP locations; numerical computation ONLY validates RF predictions."""
from __future__ import annotations
import json, math, os, pathlib, re, logging
from typing import Any
from functools import lru_cache
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT=pathlib.Path(__file__).resolve().parents[1]
STYLE_FILE=ROOT/'AI_AGENT_STYLE.md'
def style_text():
    # Re-read on each request: updating the Markdown does not require modifying Python.
    return STYLE_FILE.read_text(encoding='utf-8')
app=FastAPI(title='RSSI Heatmap — Groq LLM Agent',version='5.0')
# GitHub Pages is a separate HTTPS origin. CORS is NOT access control.
allowed_origins=[u.strip().rstrip('/') for u in os.getenv(
    'CORS_ORIGINS', 'https://liao0510.github.io,http://localhost:5500,http://127.0.0.1:5500'
).split(',') if u.strip()]
app.add_middleware(CORSMiddleware, allow_origins=allowed_origins,
    allow_methods=['GET','POST','OPTIONS'],
    allow_headers=['Content-Type','ngrok-skip-browser-warning'])

class Payload(BaseModel):
    map:dict[str,Any]
    aps:list[dict[str,Any]]=Field(default_factory=list)
    clients:list[dict[str,Any]]=Field(default_factory=list)
    indoor:list[int]
    total_ap:int=Field(ge=1,le=12)
    power:float=Field(default=20,ge=-30,le=60)
    freq:float=Field(default=5000,gt=100,le=100000)
    threshold:float=Field(default=-60,ge=-150,le=10)
    material_losses:dict[str,float]=Field(default_factory=lambda:{'0':0,'1':1,'3':3,'6':6,'10':10})
    coverage_weight:float=Field(default=.7,ge=0,le=1)

class ChatPayload(Payload):
    message:str=Field(min_length=1,max_length=2000)
    recommendation:dict[str,Any]|None=None
    history:list[dict[str,str]]=Field(default_factory=list)


def require_key():
    if not os.getenv('GROQ_API_KEY'):
        raise HTTPException(503,'尚未設定 GROQ_API_KEY：本版本不使用 Greedy 或規則式假 AI 回覆。')


def model():
    return os.getenv('GROQ_MODEL','openai/gpt-oss-20b')


def client():
    from openai import OpenAI
    return OpenAI(api_key=os.environ['GROQ_API_KEY'],base_url='https://api.groq.com/openai/v1',timeout=25,max_retries=0)


def prepare(p:Payload):
    m=p.map
    try:
        w=int(m['width']);h=int(m['height'])
        if not (10<=w<=250 and 10<=h<=250):raise ValueError('地圖尺寸須介於 10～250')
        walls=np.asarray(m['wall_map'],dtype=np.int16)
        forbidden=np.asarray(m.get('forbidden',np.zeros((h,w),dtype=int)),dtype=np.int16)
        mask=np.asarray(p.indoor,dtype=np.int8).reshape(h,w)
        if walls.shape!=(h,w) or forbidden.shape!=(h,w):raise ValueError('地圖矩陣尺寸不符合')
        if len(p.aps)>p.total_ap:raise ValueError('AP 已超出總數')
        valid=(mask==1)&(walls==0)
        usable=valid&(forbidden==0)
        if not valid.any():raise ValueError('沒有有效室內格點')
        losses=np.zeros((h,w),dtype=np.float32)
        for v in np.unique(walls):
            if str(int(v)) not in p.material_losses:raise ValueError('不支援的材質')
            d=float(p.material_losses[str(int(v))])
            if not 0<=d<=100:raise ValueError('材質衰減係數錯誤')
            losses[walls==v]=d
        for ap in p.aps:
            x=int(ap['x']);y=int(ap['y'])
            if not (0<=x<w and 0<=y<h and usable[y,x]):raise ValueError('已有 AP 座標無效')
        return w,h,walls,forbidden,valid,usable,losses
    except (ValueError,KeyError,TypeError,IndexError) as exc:
        raise HTTPException(400,f'地圖格式錯誤：{exc}') from exc


def rx_vector(ax,ay,xs,ys,loss,power,freq):
    """Same approximate ray-step loss as original Lite app. NOT an AP optimizer."""
    dx=xs.astype(np.float32)-ax;dy=ys.astype(np.float32)-ay
    dist=np.maximum(.1,np.hypot(dx,dy)*.1)
    fspl=32.44+20*np.log10(freq)+20*np.log10(dist/1000)
    paths=np.zeros(len(xs),dtype=np.float32)
    last=np.full(len(xs),-1,dtype=np.int32)
    steps=np.ceil(np.maximum(np.abs(dx),np.abs(dy))*3).astype(np.int32)
    H,W=loss.shape
    for k in range(int(steps.max(initial=0))+1):
        active=steps>=k
        if not active.any():break
        ids=np.flatnonzero(active)
        t=np.divide(k,steps[ids],out=np.zeros(len(ids),dtype=np.float32),where=steps[ids]>0)
        ix=np.clip(np.floor(ax+0.5+dx[ids]*t).astype(int),0,W-1)
        iy=np.clip(np.floor(ay+0.5+dy[ids]*t).astype(int),0,H-1)
        cell=iy*W+ix
        changed=cell!=last[ids]
        paths[ids[changed]]+=loss[iy[changed],ix[changed]]
        last[ids]=cell
    return power-fspl-paths


def map_tiles(prep, sx, sy, best, threshold, parts=10):
    """Compact spatial wall/forbidden/weakness distribution, no location optimization."""
    w,h,walls,forbidden,valid,usable,loss=prep
    tiles=[]
    for gy in range(parts):
        row=[]
        for gx in range(parts):
            x0,x1=gx*w//parts,(gx+1)*w//parts
            y0,y1=gy*h//parts,(gy+1)*h//parts
            if x1<=x0 or y1<=y0:
                row.append(None);continue
            area=walls[y0:y1,x0:x1]
            indoor=valid[y0:y1,x0:x1]
            place=usable[y0:y1,x0:x1]
            s=(sx>=x0)&(sx<x1)&(sy>=y0)&(sy<y1)
            vals=best[s]
            # [wall %, forbidden %, indoor %, weak % of RF samples, dominant wall material]
            nonzero=area[area>0]
            mat=int(np.bincount(nonzero).argmax()) if len(nonzero) else 0
            row.append([int(round(np.mean(area!=0)*100)),int(round(np.mean(forbidden[y0:y1,x0:x1]!=0)*100)),
                        int(round(np.mean(indoor)*100)),
                        int(round(np.mean(vals<threshold)*100)) if len(vals) else None,mat])
        tiles.append(row)
    return tiles


def wall_segments(walls, max_segments=320):
    """Consecutive wall runs along a row, bounded so large maps remain fast to prompt."""
    segments=[]
    for y,row in enumerate(walls):
        x=0
        while x<len(row):
            mat=int(row[x]);x0=x
            while x<len(row) and int(row[x])==mat:x+=1
            if mat:
                if len(segments)>=max_segments:
                    return segments,True
                segments.append([y,x0,x-1,mat])
    return segments,False


def make_anchors(prep,aps,best,sx,sy,threshold,grid=7):
    """Geometry-only legal candidate generation, not a greedy or RSSI-scored search."""
    w,h,walls,forbidden,valid,usable,loss=prep
    occupied={(int(a['x']),int(a['y'])) for a in aps}
    anchors=[]
    for gy in range(grid):
        for gx in range(grid):
            x0,x1=gx*w//grid,(gx+1)*w//grid
            y0,y1=gy*h//grid,(gy+1)*h//grid
            yy,xx=np.where(usable[y0:y1,x0:x1])
            if len(xx)==0:continue
            xx=xx+x0;yy=yy+y0
            midx=(x0+x1-1)/2;midy=(y0+y1-1)/2
            order=np.argsort((xx-midx)**2+(yy-midy)**2)
            chosen=None
            for k in order:
                point=(int(xx[k]),int(yy[k]))
                if point not in occupied:
                    chosen=point;break
            if chosen is None:continue
            x,y=chosen
            near_wall=int(np.count_nonzero(walls[max(0,y-4):min(h,y+5),max(0,x-4):min(w,x+5)]))
            near_ap=min((round(math.hypot(x-a['x'],y-a['y']),1) for a in aps),default=None)
            sampled=(sx>=x0)&(sx<x1)&(sy>=y0)&(sy<y1)
            cell_best=best[sampled]
            anchors.append({'id':f'P{len(anchors)+1:02}', 'x':x,'y':y,
                            'tile':[gx,gy],
                            'weak_pct':int(round(100*float(np.mean(cell_best<threshold)))) if len(cell_best) else None,
                            'near_walls':near_wall,'nearest_ap_cells':near_ap})
    return anchors


def map_context(p,prep):
    """One compact JSON snapshot for each LLM call; only RF measurement, no placement scoring."""
    w,h,walls,forbidden,valid,usable,loss=prep
    iy,ix=np.where(valid)
    stride=max(1,math.ceil(len(ix)/450))
    sx,sy=ix[::stride],iy[::stride]
    best=np.full(len(sx),-np.inf,dtype=np.float32)
    for a in p.aps:
        best=np.maximum(best,rx_vector(int(a['x']),int(a['y']),sx,sy,loss,float(a.get('power',p.power)),p.freq))
    covered=best>=p.threshold
    avg=round(float(np.mean(best)),1) if p.aps and len(best) else None
    current={'avg_rssi_dbm':avg,'coverage_pct':round(100*float(covered.mean()),1) if len(best) else 0,
             'sampled_cells':len(sx),'indoor_cells':int(valid.sum()),'weak_sampled_cells':int((~covered).sum())}
    segments,truncated=wall_segments(walls,max_segments=160)
    anchors=make_anchors(prep,p.aps,best,sx,sy,p.threshold)
    context={
       'map':{'width':w,'height':h,'cell_m':0.1,'origin':'top-left','axes':'x right,y down'},
       'ap_budget':{'total':p.total_ap,'placed':len(p.aps),'remaining':p.total_ap-len(p.aps)},
       'aps':[{'x':int(a['x']),'y':int(a['y'])} for a in p.aps],
       'clients':[[int(c['x']),int(c['y'])] for c in p.clients[:20]],
       'radio':{'power_dbm':p.power,'freq_mhz':p.freq,'rssi_threshold_dbm':p.threshold,'coverage_weight':p.coverage_weight},
       'materials_loss_db_per_cell':p.material_losses,
       'current_rf_sample':current,
       'spatial_tiles':{'grid':'10x10','columns':'left-to-right','rows':'top-to-bottom',
           'entry':'[wall%,forbidden%,indoor%,weak_sample%,major_wall_material_id]',
           'values':map_tiles(prep,sx,sy,best,p.threshold)},
       'wall_runs':{'format':'[y,x_start,x_end,material_id]','segments':segments,'truncated':truncated},
       'legal_candidates':anchors,
       'candidate_note':'Geometry-only evenly distributed legal empty points, not ranked by any numerical optimizer. Choose ID by reasoning over obstacles, signal weak tiles, existing AP locations, and total AP budget.'
    }
    return context,best,(sx,sy)


def compact(text,limit=20):
    value=re.sub(r'\s+',' ',str(text or '')).strip()
    return value[:limit] or '依地圖狀況規劃'


def recommendation_schema(anchors):
    return {'type':'json_schema','json_schema':{'name':'ap_placement_choice','strict':True,'schema':{
       'type':'object','properties':{
           'candidate_id':{'type':'string','enum':[a['id'] for a in anchors]},
           'reason':{'type':'string'},'note':{'type':'string'}},
       'required':['candidate_id','reason','note'],'additionalProperties':False}}}

def predict(p,prep,best,coordinates,point):
    w,h,walls,forbidden,valid,usable,loss=prep
    x,y=point
    sx,sy=coordinates
    candidate=rx_vector(x,y,sx,sy,loss,p.power,p.freq)
    after=np.maximum(best,candidate)
    cv=lambda v:round(float(np.mean(v>=p.threshold)*100),2)
    av=lambda v:round(float(np.mean(np.where(np.isfinite(v),v,-110))),2)
    return {'coverage':cv(after),'avg_rssi':av(after),'sampled_cells':len(sx),'delta_coverage':round(cv(after)-cv(best),2),'delta_avg_rssi':round(av(after)-av(best),2)}


def call_groq(messages, max_tokens=160, response_format=None):
    """One Groq call. Strict JSON schema for recommendation; plain chat for open questions."""
    try:
        kwargs={'model':model(),'messages':messages,'temperature':0.1,
                'max_completion_tokens':max_tokens,'reasoning_effort':'low'}
        if response_format is not None:kwargs['response_format']=response_format
        response=client().chat.completions.create(**kwargs)
        content=response.choices[0].message.content
        if not content:raise ValueError('模型沒有回傳內容，請確認 max_completion_tokens。')
        return content.strip()
    except HTTPException:
        raise
    except Exception as exc:
        logging.exception('Groq request failed')
        # Upstream failure should be distinguishable from FastAPI/ngrok connectivity.
        code=getattr(exc,'status_code',None)
        if code==429:
            raise HTTPException(429,'Groq 請求過於頻繁，請稍後再試。') from exc
        if code==401:
            raise HTTPException(502,'Groq API Key 無效，請檢查 Colab Secrets。') from exc
        if code==400:
            raise HTTPException(502,'Groq 拒絕此次請求（400）。請確認模型支援 Strict Structured Outputs，預設使用 openai/gpt-oss-20b。') from exc
        raise HTTPException(502,'Groq 模型呼叫失敗：'+str(exc)[:180]) from exc

@app.get('/api/health')
def health():return {'status':'ok','llm_enabled':bool(os.getenv('GROQ_API_KEY')),'provider':'Groq','model':model(),'placement':'LLM only','version':'5.0'}

@app.post('/api/map-state')
def map_state(p:Payload):
    """Same JSON that is sent to the LLM; useful for homework demonstration or debugging."""
    prep=prepare(p)
    context,_,_=map_context(p,prep)
    return context

@app.post('/api/recommend')
def recommend(p:Payload):
    require_key()
    prep=prepare(p)
    ctx,best,coords=map_context(p,prep)
    remain=p.total_ap-len(p.aps)
    current=ctx['current_rf_sample']
    if remain<=0:
        return {'status':'budget_reached','remaining':0,'current':current,'recommendation':None,
                'message':'位置:無\n理由:已達AP總數\n備註:無需新增','method':'Groq LLM'}
    anchors=ctx['legal_candidates']
    if not anchors:raise HTTPException(422,'沒有合法的室內候選座標。')
    msgs=[
      {'role':'system','content':style_text()+'\n你是 AP 部署決策者。先考量所有剩餘 AP 的未來分布與房間分工，然後才決定這一顆；不可只追逐目前最弱 RSSI。從合法候選 ID 選一個。JSON 僅回 candidate_id,reason,note，不得創造座標或數值，理由及備註各20字內。'},
      {'role':'user','content':'完整的精簡地圖狀態 JSON 如下，請分析後選一個合法候選ID。\n'+json.dumps(ctx,ensure_ascii=False,separators=(',',':'))}
    ]
    raw=call_groq(msgs,max_tokens=170,response_format=recommendation_schema(anchors))
    try:
        choice=json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(502,'Groq 回傳非 JSON，請檢查模型設定。') from exc
    selected_id=choice.get('candidate_id')
    chosen=next((a for a in anchors if a['id']==selected_id),None)
    if chosen is None:raise HTTPException(422,'Groq 選擇的候選 ID 不在合法列表中，已拒絕部署。')
    x,y=chosen['x'],chosen['y']
    if not prep[5][y,x] or (x,y) in {(int(a['x']),int(a['y'])) for a in p.aps}:
        raise HTTPException(422,'Groq 選擇的座標不合法，已拒絕部署。')
    after=predict(p,prep,best,coords,(x,y))
    reason=compact(choice.get('reason'))
    note=compact(choice.get('note'))
    message=f'位置:({x}, {y})\n理由:{reason}\n備註:{note}'
    return {'status':'ok','remaining':remain,'current':current,'after_next':after,
            'recommendation':{'x':x,'y':y,'delta_coverage':after['delta_coverage'],
                               'delta_avg_rssi':after['delta_avg_rssi']},
            'plan':[{'x':x,'y':y}],'weak_areas':[],
            'message':message,'reason':reason,'note':note,
            'method':'Groq LLM + Strict JSON Schema; geometry validation; RSSI verification','model':model()}

@app.post('/api/chat')
def chat(p:ChatPayload):
    require_key()
    prep=prepare(p)
    ctx,best,coords=map_context(p,prep)
    coords_mentions=re.findall(r'[（(]\s*(\d{1,3})\s*[,，]\s*(\d{1,3})\s*[)）]',p.message)
    spot=[]
    for a,b in coords_mentions[:6]:
        x,y=int(a),int(b);w,h,walls,forbidden,valid,usable,loss=prep
        if 0<=x<w and 0<=y<h:
            vals=[float(rx_vector(int(ap['x']),int(ap['y']),np.array([x]),np.array([y]),loss,float(ap.get('power',p.power)),p.freq)[0]) for ap in p.aps]
            spot.append({'coord':[x,y],'wall_material':int(walls[y,x]),'forbidden':bool(forbidden[y,x]),'is_indoor':bool(valid[y,x]),'deployable':bool(usable[y,x]),'rssi_dbm':round(max(vals),2) if vals else None})
    report={'map_state':{k:v for k,v in ctx.items() if k!='legal_candidates'},'exact_mentioned_coords':spot,
            'latest_recommendation':p.recommendation if p.recommendation and p.recommendation.get('status')=='ok' else None}
    hist=[]
    for m in p.history[-4:]:
        if m.get('role') in ('user','assistant') and isinstance(m.get('content'),str):
            hist.append({'role':m['role'],'content':m['content'][:240]})
    detailed=bool(re.search(r'詳細|完整|步驟|公式|推導|逐一|解釋清楚',p.message))
    msgs=[{'role':'system','content':style_text()+'\n你是可以自由回答地圖問題的 LLM。一般回答1～2句，60字內。使用者要求詳細說明時可較長。不要捏造數值或自稱已修改地圖。'},
          {'role':'user','content':'當前地圖 JSON：'+json.dumps(report,ensure_ascii=False,separators=(',',':'))},*hist,
          {'role':'user','content':p.message}]
    reply=call_groq(msgs,max_tokens=300 if detailed else 125)
    if not detailed and len(reply)>100:
        reply=reply[:100].rstrip('，、；： ')+'。'
    return {'reply':reply,'mode':'groq','model':model()}

app.mount('/',StaticFiles(directory=str(ROOT),html=True),name='frontend')
