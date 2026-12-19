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
app=FastAPI(title='RSSI Heatmap — Groq LLM Agent',version='8.0')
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
    """100 compact tiles: [wall%, indoor-deployable%, weak RSSI%]."""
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
            legal=usable[y0:y1,x0:x1]
            samples=(sx>=x0)&(sx<x1)&(sy>=y0)&(sy<y1)
            vals=best[samples]
            row.append([int(round(np.mean(area!=0)*100)),
                        int(round(np.mean(legal)*100)),
                        int(round(np.mean(vals<threshold)*100)) if len(vals) else None])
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
    """Offer two distinct legal candidates per region, not only grid midpoints.

    Candidate sampling is geometric rather than a placement optimizer. The LLM
    remains the decision maker; Python estimates marginal RF changes for evidence.
    """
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
            # Two candidate locations with different offsets, rather than
            # forcing all APs into exactly the same grid-center y-coordinate.
            targets=[(x0+(x1-x0)*.35,y0+(y1-y0)*.30),
                     (x0+(x1-x0)*.70,y0+(y1-y0)*.72)]
            selected=[]
            for tx,ty in targets:
                ordering=np.argsort((xx-tx)**2+(yy-ty)**2)
                for k in ordering:
                    xy=(int(xx[k]),int(yy[k]))
                    if xy not in occupied and xy not in selected and all(math.hypot(xy[0]-z[0],xy[1]-z[1])>=3 for z in selected):
                        selected.append(xy)
                        break
            for x,y in selected:
                anchors.append({'id':f'P{len(anchors)+1:03}', 'x':x,'y':y,'tile':[gx,gy]})
    return anchors


def assess_candidates(p,prep,best,coords,anchors):
    """Simulated marginal gains of legal candidate placements, NOT auto-placement."""
    sx,sy=coords
    usable_n=max(1,len(best))
    before=np.isfinite(best) & (best>=p.threshold)
    baseline=np.where(np.isfinite(best),best,-110.0)
    gains={}
    for a in anchors:
        rx=rx_vector(a['x'],a['y'],sx,sy,prep[6],p.power,p.freq)
        combined=np.maximum(best,rx)
        cov=float((combined>=p.threshold).mean()*100)
        delta_cov=round(cov-float(before.mean()*100),2)
        delta_mean=round(float((np.where(np.isfinite(combined),combined,-110)-baseline).mean()),2)
        gains[a['id']]={'coverage_pp':delta_cov,'mean_rssi_db':delta_mean}
    return gains


def assess_plan(p,prep,best,coords,plan):
    """Joint RF evaluation, accounting for overlapping AP service areas."""
    sx,sy=coords
    initial=np.where(np.isfinite(best),best,-110.0)
    current=best.copy()
    before_cov=round(float((best>=p.threshold).mean()*100),2)
    steps=[]
    for a in plan:
        rx=rx_vector(int(a['x']),int(a['y']),sx,sy,prep[6],p.power,p.freq)
        old_cov=float((current>=p.threshold).mean()*100)
        old_mean=float(np.where(np.isfinite(current),current,-110).mean())
        current=np.maximum(current,rx)
        steps.append({'ap':a['ap'],
                      'added_coverage_pp':round(float((current>=p.threshold).mean()*100)-old_cov,2),
                      'added_avg_rssi_db':round(float(np.where(np.isfinite(current),current,-110).mean())-old_mean,2)})
    coverage=round(float((current>=p.threshold).mean()*100),2)
    mean=round(float(np.where(np.isfinite(current),current,-110).mean()),2)
    return {'baseline_coverage_pct':before_cov,
            'final_coverage_pct':coverage,
            'coverage_gain_pp':round(coverage-before_cov,2),
            'baseline_avg_rssi_dbm':round(float(initial.mean()),2),
            'final_avg_rssi_dbm':mean,
            'avg_rssi_gain_db':round(mean-float(initial.mean()),2),
            'sampled_cells':len(sx),'per_ap':steps}


def map_context(p,prep):
    """Token-lean LLM snapshot; full map stays on server for legal-coordinate validation.

    Map is 10x10 summarized, not a lossless 100x100 wall_map. Wall runs prioritize
    longer obstacles, with truncation explicitly reported, to avoid misleading claims.
    Candidate positions sampled across 7x7 regions with two offsets per region.
    """
    w,h,walls,forbidden,valid,usable,loss=prep
    iy,ix=np.where(valid)
    stride=max(1,math.ceil(len(ix)/400))
    sx,sy=ix[::stride],iy[::stride]
    best=np.full(len(sx),-np.inf,dtype=np.float32)
    for a in p.aps:
        best=np.maximum(best,rx_vector(int(a['x']),int(a['y']),sx,sy,loss,float(a.get('power',p.power)),p.freq))
    covered=best>=p.threshold
    avg=round(float(np.mean(best)),1) if p.aps and len(best) else None
    current={'avg_dbm':avg,'coverage_pct':round(100*float(covered.mean()),1) if len(best) else 0,
             'sample_n':len(sx),'indoor_n':int(valid.sum())}
    all_segments,_=wall_segments(walls,max_segments=w*h)
    # Prioritize longer, more informative wall runs, not simply the first rows.
    wall_limit=int(os.getenv('GROQ_WALL_RUN_LIMIT','48'))
    wall_limit=max(0,min(wall_limit,100))
    segments=sorted(sorted(all_segments,key=lambda s: (-(s[2]-s[1]+1),s[0],s[1]))[:wall_limit],key=lambda s:(s[0],s[1]))
    anchors=make_anchors(prep,p.aps,best,sx,sy,p.threshold,grid=7)
    marginal=assess_candidates(p,prep,best,(sx,sy),anchors)
    context={
       'map':[w,h,0.1], # width,height,cell size (metres), origin top-left
       'budget':[p.total_ap,len(p.aps),p.total_ap-len(p.aps)], # total,placed,remaining
       'aps':[[int(a['x']),int(a['y'])] for a in p.aps],
       'radio':[p.power,p.freq,p.threshold,round(p.coverage_weight,2)],
       'loss_db':{k:v for k,v in p.material_losses.items() if int(k)!=0},
       'rf':current,
       'tiles':map_tiles(prep,sx,sy,best,p.threshold), # row-major 10x10 [wall%,deployable%,weak%]
       'walls':segments, # [y,x0,x1,material] longest first, then sorted spatially
       'walls_partial':len(all_segments)>len(segments),
       'candidates':[[a['id'],a['x'],a['y'],marginal[a['id']]['coverage_pp'],marginal[a['id']]['mean_rssi_db']] for a in anchors],
       'candidate_format':'[ID,x,y,delta_coverage_pp,delta_mean_rssi_db]; gains are simulated vs current APs, NOT additive',
    }
    return context,best,(sx,sy),anchors



def rectangles_for_values(array, include):
    """Lossless 2D RLE: rectangles [x0,y0,x1,y1,value], inclusive coordinates.

    Identical horizontal runs on consecutive rows merge into one rectangle.
    No segments are discarded: this is for LLM map understanding, not an optimizer.
    """
    height,width=array.shape
    finished=[]
    active={}
    for y in range(height):
        row=array[y]
        runs=[]
        x=0
        while x<width:
            v=int(row[x]); x0=x
            while x<width and int(row[x])==v:
                x+=1
            if include(v):
                runs.append((x0,x-1,v))
        current=set(runs)
        for key,rect in active.items():
            if key not in current:
                finished.append(rect)
        updated={}
        for key in runs:
            if key in active:
                rect=active[key]
                rect[3]=y
                updated[key]=rect
            else:
                x0,x1,v=key
                updated[key]=[x0,y,x1,y,v]
        active=updated
    finished.extend(active.values())
    return sorted(finished,key=lambda r:(r[1],r[0],r[2],r[3]))


def full_map_layout(prep):
    """Complete, lossless walls/forbidden/indoor geometry for every chat turn."""
    w,h,walls,forbidden,valid,usable,loss=prep
    # indoor mask must be reconstructed from valid OR wall cells; use user's indoor
    # input separately in build_chat_report, not the 'valid' RF mask.
    return {
        'rect_format':'[x0,y0,x1,y1,value], inclusive; coordinates origin top-left',
        'walls_rect':rectangles_for_values(walls,lambda v:v!=0),
        'forbidden_rect':rectangles_for_values(forbidden,lambda v:v!=0),
    }


def parse_explicit_aps(message):
    """Accept 'AP1:(51,35)、AP2(21,35)' in user questions.

    Unnamed coordinates (e.g., asking about a new location) are never treated as
    already deployed APs. Duplicated AP indexes do not create extra APs.
    """
    matches=re.findall(r'(?i)AP\s*(\d{1,2})\s*[:：=]?\s*[（(]\s*(\d{1,3})\s*[,，]\s*(\d{1,3})\s*[)）]',message)
    if not matches:
        return None
    # Treat written coordinates as existing APs only when context says so.
    # Otherwise 'AP3:(...) 好嗎？' might just be a hypothetical question.
    if not re.search(r'目前|現有|已放|已部署|已設|現在|既有',message) and not any(int(m[0])==1 for m in matches):
        return None
    ap_by_index={}
    for index,x,y in matches:
        ap_by_index[int(index)]={'x':int(x),'y':int(y)}
    return [ap_by_index[n] for n in sorted(ap_by_index)]


def is_multi_ap_request(message):
    """Route multi-AP chat questions to the dedicated validated planning path."""
    ap=bool(re.search(r'AP|基地台|存取點',message,re.I))
    planning=bool(re.search(r'推薦|規劃|部署|放置|位置|安排|生成|產生|放哪|怎麼放|分析|建議|選址|要放|放在|放到',message))
    many=bool(re.search(r'剩餘|剩下|其餘|全部|所有|每顆|各顆|多顆|一次|分別|三顆|三個|二顆|兩顆|四顆|五顆|六顆|\d+\s*(?:顆|個)',message))
    return ap and planning and many


def multi_ap_schema(anchors):
    ids=[a['id'] for a in anchors]
    return {'type':'json_schema','json_schema':{'name':'multi_ap_placement_plan','strict':True,'schema':{
       'type':'object','properties':{
           'plan':{'type':'array','items':{'type':'object','properties':{
               'candidate_id':{'type':'string','enum':ids},
               'reason':{'type':'string'},'note':{'type':'string'}},
               'required':['candidate_id','reason','note'],'additionalProperties':False}}},
       'required':['plan'],'additionalProperties':False}}}


def chat_report(p,prep,ctx,spot):
    w,h,walls,forbidden,valid,usable,loss=prep
    indoor=np.asarray(p.indoor,dtype=np.int8).reshape(h,w)
    layout=full_map_layout(prep)
    layout['indoor_rect']=rectangles_for_values(indoor,lambda v:v==1)
    report={'map_state':ctx,'complete_layout':layout,'exact_mentioned_coords':spot}
    # Explicit status helps audit that chat does not silently drop candidates.
    return report


def plan_many_aps(p,prep,ctx,anchors,report,best,coords):
    remaining=p.total_ap-len(p.aps)
    if remaining<=0:
        return {'reply':'目前已達總 AP 數量上限，沒有剩餘位置需要規劃。','mode':'multi_ap_plan','plan':[],'model':model()}
    occupied={(int(a['x']),int(a['y'])) for a in p.aps}
    allowed={a['id']:a for a in anchors if (a['x'],a['y']) not in occupied}
    if len(allowed)<remaining:
        raise HTTPException(422,f'合法候選點不足：需要 {remaining} 個，目前只有 {len(allowed)} 個。')
    marginal=assess_candidates(p,prep,best,coords,anchors)
    # Ratings are evidence for the LLM, not the coordinates automatically selected.
    best_individual=max((v['coverage_pp'] for v in marginal.values()),default=0.0)
    instruction=(
       f'請選出剩餘 {remaining} 顆 AP 的整組部署計畫。你是選址決策者，'
       'Python 不替你決定位置。map_state 中 candidates 每項為'
       '[ID,x,y,單顆覆蓋改善百分點,平均RSSI改善dB]。'
       '這些改善是獨立於現有AP模擬的邊際值，不能直接加總，'
       '需要考慮AP之間的重複覆蓋、穿牆、各區弱訊號以及剩餘預算。'
       '請優先改善未覆蓋區域，選取不同區域，尤其檢視下半部與遠離已部署AP的隔間。'
       '絕對不能只因座標靠近網格中心就選位置，也不可機械地挑相同y。'
       f'必須回傳恰好 {remaining} 個不同候選ID，reason/note 各20字以內，'
       '請不要宣稱覆蓋率提升，除非評估資料支持。'
       '輸出僅包含指定的 JSON plan 陣列。'
    )
    base_messages=[
        {'role':'system','content':style_text()+'\n'+instruction},
        {'role':'user','content':'以下地圖 JSON 包含完整無損矩形布局、目前AP、全部候選點與每點RF增益。先分析整體分布，再回傳合法計畫：\n'+json.dumps(report,ensure_ascii=False,separators=(',',':'))},
        {'role':'user','content':p.message},
    ]
    attempts=[]
    for attempt in range(2):
        msgs=list(base_messages)
        if attempts:
            feedback=attempts[-1]
            msgs.append({'role':'user','content':
                '前一方案整體覆蓋改善不足，請重新選擇不同候選區域，不要重複上一方案。'
                '前次候選 ID='+','.join(feedback['ids'])+
                f'；整體覆蓋改善 {feedback["gain"]} 百分點，'
                f'但有合法單點可改善 {best_individual} 百分點。' +
                feedback.get('why','') +
                '請重新檢查地圖下半部、牆壁、弱訊號區並輸出完整JSON。'})
        raw=call_groq(msgs,max_tokens=min(1500,450+remaining*180),response_format=multi_ap_schema(anchors))
        try:
            decoded=json.loads(raw)
            choices=decoded['plan']
        except (ValueError,KeyError,TypeError) as exc:
            raise HTTPException(502,'Groq 未回傳有效的多 AP 規劃 JSON，請重試。') from exc
        if not isinstance(choices,list) or len(choices)!=remaining:
            raise HTTPException(502,f'Groq 應回傳 {remaining} 顆 AP，但實際筆數不符。')
        selected=set();plan=[]
        for i,item in enumerate(choices):
            cid=item.get('candidate_id') if isinstance(item,dict) else None
            anchor=allowed.get(cid)
            if not anchor or cid in selected:
                raise HTTPException(502,'Groq 回傳重複或不合法 AP 候選點，已拒絕結果。')
            selected.add(cid)
            x,y=anchor['x'],anchor['y']
            if not prep[5][y,x] or (x,y) in occupied:
                raise HTTPException(502,'Groq 回傳位置不合法，已拒絕結果。')
            plan.append({'ap':len(p.aps)+i+1,'candidate_id':cid,'x':x,'y':y,
                        'reason':compact(item.get('reason')),'note':compact(item.get('note'))})
        evaluation=assess_plan(p,prep,best,coords,plan)
        gain=evaluation['coverage_gain_pp']
        # Catch candidates that add almost no benefit while a demonstrably
        # better uncovered-area candidate still exists at that SAME step.
        current_rf=best.copy()
        wasted=[]
        sx,sy=coords
        for a in plan:
            step_gains=assess_candidates(p,prep,current_rf,coords,anchors)
            best_remaining=max((v['coverage_pp'] for k,v in step_gains.items()
                               if k not in {x['candidate_id'] for x in plan if x['ap']<a['ap']}),default=0)
            selected_gain=step_gains[a['candidate_id']]['coverage_pp']
            if best_remaining>=1.0 and selected_gain+0.35<best_remaining*0.35:
                wasted.append((a['ap'],selected_gain,best_remaining))
            current_rf=np.maximum(current_rf,rx_vector(a['x'],a['y'],sx,sy,prep[6],p.power,p.freq))
        poor_total=gain+0.3 < best_individual*0.70
        print(f'[Groq PlanAudit] attempt={attempt+1} ids={[x["candidate_id"] for x in plan]} '
              f'joint_coverage_gain_pp={gain} max_single_candidate_gain_pp={best_individual} '
              f'avg_rssi_gain_db={evaluation["avg_rssi_gain_db"]} wasted={wasted}',flush=True)
        # Quality validation never chooses the APs; it can only request LLM revision.
        if poor_total or wasted:
            if attempt==0:
                why=('；'+ '；'.join(f'AP{a} 僅增加{v}百分點，其他候選最多可增加{b}百分點' for a,v,b in wasted)) if wasted else ''
                attempts.append({'ids':[a['candidate_id'] for a in plan], 'gain':gain,'why':why})
                continue
            raise HTTPException(502,'Groq 兩次選出的 AP 組合仍有明顯無效部署，已拒絕不合理結果；沒有使用數值演算法代替 LLM 選址。')
        message='\n\n'.join(f"AP{a['ap']}\n位置:({a['x']}, {a['y']})\n理由:{a['reason']}\n備註:{a['note']}" for a in plan)
        return {'reply':message,'mode':'multi_ap_plan','plan':plan,'model':model(),
                'map_included':True,'candidates_included':True,'map_layout_complete':True,
                'evaluation':evaluation,'quality_checked':True,'retry_count':attempt}
    raise HTTPException(502,'Groq 規劃無法通過聯合覆蓋驗證。')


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
        usage=getattr(response,'usage',None)
        if usage is not None:
            pt=getattr(usage,'prompt_tokens',None)
            ct=getattr(usage,'completion_tokens',None)
            total=getattr(usage,'total_tokens',None)
            details=getattr(usage,'prompt_tokens_details',None)
            cached=getattr(details,'cached_tokens',None) if details else None
            print(f'[Groq Tokens] model={model()} input={pt} output={ct} total={total} cached={cached}',flush=True)
        else:
            print('[Groq Tokens] API 未提供 usage 資訊',flush=True)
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
            headers=getattr(getattr(exc,'response',None),'headers',{})
            retry=headers.get('retry-after') if headers else None
            print(f'[Groq RateLimit] status=429 retry-after={retry or "unknown"}',flush=True)
            raise HTTPException(429,'Groq 額度／頻率限制'+(f'，約 {retry} 秒後再試。' if retry else '，請到 Groq Console 查看。')) from exc
        if code==401:
            raise HTTPException(502,'Groq API Key 無效，請檢查 Colab Secrets。') from exc
        if code==413:
            raise HTTPException(413,'Groq 請求內容超過限制，請減少地圖資料或等待 TPM 恢復。') from exc
        if code==400:
            raise HTTPException(502,'Groq 拒絕此次請求（400）。請確認模型支援 Strict Structured Outputs，預設使用 openai/gpt-oss-20b。') from exc
        raise HTTPException(502,'Groq 模型呼叫失敗：'+str(exc)[:180]) from exc

@app.get('/api/health')
def health():return {'status':'ok','llm_enabled':bool(os.getenv('GROQ_API_KEY')),'provider':'Groq','model':model(),'placement':'LLM only','version':'8.0'}

@app.post('/api/map-state')
def map_state(p:Payload):
    """Same JSON that is sent to the LLM; useful for homework demonstration or debugging."""
    prep=prepare(p)
    context,_,_,_=map_context(p,prep)
    return context

@app.post('/api/chat-map-state')
def chat_map_state(p:Payload):
    """Preview exact complete chat map JSON without invoking Groq."""
    prep=prepare(p)
    ctx,_,_,_=map_context(p,prep)
    return chat_report(p,prep,ctx,[])

@app.post('/api/recommend')
def recommend(p:Payload):
    require_key()
    prep=prepare(p)
    ctx,best,coords,anchors=map_context(p,prep)
    remain=p.total_ap-len(p.aps)
    current=ctx['rf']
    if remain<=0:
        return {'status':'budget_reached','remaining':0,'current':current,'recommendation':None,
                'message':'位置:無\n理由:已達AP總數\n備註:無需新增','method':'Groq LLM'}
    if not anchors:raise HTTPException(422,'沒有合法的室內候選座標。')
    msgs=[
      {'role':'system','content':style_text()+'\n任務：先考慮全部剩餘AP的區域分工，再選本次合法候選ID。只輸出規定JSON。'},
      {'role':'user','content':'地圖JSON（map=[寬,高,格長m]，budget=[總,已放,剩餘]；tiles為10x10列優先[牆%,可放%,弱訊號%]；walls=[y,x0,x1,材質]，partial表示不完整；candidates=[ID,x,y]，座標左上原點）：'+json.dumps(ctx,ensure_ascii=False,separators=(',',':'))}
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
    # If AP1/AP2 are explicitly stated in question, use them for this inference
    # (without mutating frontend state); otherwise use the actual placed APs.
    explicit_aps=parse_explicit_aps(p.message)
    if explicit_aps is not None:
        if len(explicit_aps)>p.total_ap:
            raise HTTPException(422,'訊息中的既有 AP 數量超過總 AP 預算。')
        p=p.model_copy(update={'aps':explicit_aps})
    prep=prepare(p)
    ctx,best,coords,anchors=map_context(p,prep)
    coords_mentions=re.findall(r'[（(]\s*(\d{1,3})\s*[,，]\s*(\d{1,3})\s*[)）]',p.message)
    spot=[]
    for a,b in coords_mentions[:6]:
        x,y=int(a),int(b);w,h,walls,forbidden,valid,usable,loss=prep
        if 0<=x<w and 0<=y<h:
            vals=[float(rx_vector(int(ap['x']),int(ap['y']),np.array([x]),np.array([y]),loss,float(ap.get('power',p.power)),p.freq)[0]) for ap in p.aps]
            spot.append({'coord':[x,y],'wall_material':int(walls[y,x]),'forbidden':bool(forbidden[y,x]),'is_indoor':bool(valid[y,x]),'deployable':bool(usable[y,x]),'rssi_dbm':round(max(vals),2) if vals else None})
    report=chat_report(p,prep,ctx,spot)
    print(f'[Groq ChatMap] full_layout=true candidates={len(ctx["candidates"])} aps={len(p.aps)} budget={p.total_ap} rectangles='+str({k:len(v) for k,v in report['complete_layout'].items() if k.endswith('_rect')}),flush=True)
    report['latest_recommendation']=p.recommendation if p.recommendation and p.recommendation.get('status')=='ok' else None
    if is_multi_ap_request(p.message):
        return plan_many_aps(p,prep,ctx,anchors,report,best,coords)
    hist=[]
    for m in p.history[-2:]:
        if m.get('role') in ('user','assistant') and isinstance(m.get('content'),str):
            hist.append({'role':m['role'],'content':m['content'][:120]})
    detailed=bool(re.search(r'詳細|完整|步驟|公式|推導|逐一|解釋清楚',p.message))
    msgs=[{'role':'system','content':style_text()+'\n聊天室：預設1～2句，60字內；明確要求詳細才展開。不得編造數值。JSON 的 complete_layout 是完整布局，map_state 含所有合法 candidates。'},
          {'role':'user','content':'當前完整地圖 JSON：'+json.dumps(report,ensure_ascii=False,separators=(',',':'))},*hist,
          {'role':'user','content':p.message}]
    reply=call_groq(msgs,max_tokens=450 if detailed else 160)
    # Never cut a generated answer at an arbitrary character boundary.
    return {'reply':reply,'mode':'groq','model':model(),
            'map_included':True,'candidates_included':True,'map_layout_complete':True}

# Static frontend lives on GitHub Pages; this service only exposes /api endpoints.
# app.mount('/', StaticFiles(directory=str(ROOT), html=True), name='frontend')
