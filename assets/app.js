'use strict';
const $=id=>document.getElementById(id), canvas=$('map'),ctx=canvas.getContext('2d');
const defs={0:{name:'空白',color:'#15263b',loss:0},1:{name:'玻璃',color:'#80d4ee',loss:1},3:{name:'膠合木板',color:'#dfb67c',loss:3},6:{name:'木頭',color:'#a97541',loss:6},10:{name:'混凝土',color:'#7b8799',loss:10}};
const apColors=['#ffbe46','#42d4ff','#fb76b4','#a5e65d','#c69cff','#ff816b','#70e2b8'];
const state={map:null,aps:[],clients:[],indoor:null,manual:null,rssi:null,results:null,tool:'select',selected:null,probe:null,drag:null,pan:null,view:{scale:1,ox:0,oy:0},recommendation:null,seq:0};
let apSerial=1,clientSerial=1,recTimer=null,requestId=0,recPending=false;
const chatHistory=[];
const W=()=>state.map.width,H=()=>state.map.height,idx=(x,y)=>y*W()+x,inside=(x,y)=>x>=0&&y>=0&&x<W()&&y<H();
const clamp=(v,l,h)=>Math.max(l,Math.min(h,v));
const num=(id,fallback)=>{let n=Number($(id).value);return Number.isFinite(n)?n:fallback};
const params=()=>({power:num('power',20),freq:Math.max(100,num('freq',5000)),threshold:num('threshold',-60)});
const message=(s)=>{$('status').textContent=s};
function toast(t){const e=$('toast');e.textContent=t;e.style.display='block';clearTimeout(toast.t);toast.t=setTimeout(()=>e.style.display='none',2400)}
const fmt=(n,unit='')=>Number.isFinite(n)?n.toFixed(1)+unit:'—';
function readMap(raw){
 const w=Number(raw.width),h=Number(raw.height);
 if(!Number.isInteger(w)||!Number.isInteger(h)||w<10||h<10||w>250||h>250)throw Error('地圖需介於 10～250 格');
 if(!Array.isArray(raw.wall_map)||raw.wall_map.length!==h||raw.wall_map.some(r=>!Array.isArray(r)||r.length!==w))throw Error('wall_map 尺寸不符');
 const wall=raw.wall_map.map(row=>row.map(n=>{n=Number(n);if(!Number.isInteger(n)||!defs[n])throw Error('不支援的材質 '+n);return n}));
 let forbidden=raw.forbidden??Array.from({length:h},()=>Array(w).fill(0));
 if(!Array.isArray(forbidden)||forbidden.length!==h||forbidden.some(r=>!Array.isArray(r)||r.length!==w))throw Error('forbidden 尺寸不符');
 return {id:raw.id??0,width:w,height:h,wall_map:wall,forbidden:forbidden.map(r=>r.map(Number))};
}
function buildMask(){
 const w=W(),h=H(),outside=new Uint8Array(w*h),queue=new Int32Array(w*h);let head=0,tail=0;
 const add=(x,y)=>{if(!inside(x,y)||state.map.wall_map[y][x]!==0)return;let i=idx(x,y);if(!outside[i]){outside[i]=1;queue[tail++]=i}};
 for(let x=0;x<w;x++){add(x,0);add(x,h-1)}for(let y=0;y<h;y++){add(0,y);add(w-1,y)}
 while(head<tail){let i=queue[head++],x=i%w,y=(i/w)|0;add(x-1,y);add(x+1,y);add(x,y-1);add(x,y+1)}
 let indoor=new Uint8Array(w*h);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){let i=idx(x,y);indoor[i]=state.map.wall_map[y][x]===0&&!outside[i]?1:0;if(state.manual?.[i]===1&&state.map.wall_map[y][x]===0)indoor[i]=1;if(state.manual?.[i]===-1)indoor[i]=0}
 state.indoor=indoor;
}
const valid=(x,y)=>inside(x,y)&&state.map.wall_map[y][x]===0&&!state.map.forbidden[y][x]&&state.indoor[idx(x,y)];
function attenuation(ax,ay,x,y){const dx=x-ax,dy=y-ay,steps=Math.ceil(Math.max(Math.abs(dx),Math.abs(dy))*3);let last=-1,sum=0;for(let s=0;s<=steps;s++){let t=steps?s/steps:0,cx=clamp(Math.floor(ax+dx*t),0,W()-1),cy=clamp(Math.floor(ay+dy*t),0,H()-1),i=idx(cx,cy);if(i===last)continue;last=i;let id=state.map.wall_map[cy][cx];sum+=defs[id]?.loss??0}return sum}
function rssiAt(ap,x,y,p){let d=Math.max(.1,Math.hypot((ap.x-x)*.1,(ap.y-y)*.1));return (ap.power??p.power)-(32.44+20*Math.log10(p.freq)+20*Math.log10(d/1000))-attenuation(ap.x+.5,ap.y+.5,x+.5,y+.5)}
function recalc(needRec=false){
 if(!state.map)return;
 const started=performance.now(),w=W(),h=H(),p=params(),best=new Float32Array(w*h).fill(-Infinity);let validCount=0,covered=0,sum=0,min=Infinity,max=-Infinity;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){let i=idx(x,y);if(!state.indoor[i])continue;validCount++;for(const ap of state.aps)best[i]=Math.max(best[i],rssiAt(ap,x,y,p));if(Number.isFinite(best[i])){sum+=best[i];min=Math.min(min,best[i]);max=Math.max(max,best[i]);if(best[i]>=p.threshold)covered++}}
 state.rssi=best;state.results={valid:validCount,covered,coverage:validCount?100*covered/validCount:0,avg:state.aps.length&&validCount?sum/validCount:null,min:Number.isFinite(min)?min:null,max:Number.isFinite(max)?max:null};
 $('avgStat').textContent=fmt(state.results.avg,' dBm');$('minStat').textContent=fmt(state.results.min,' dBm');$('maxStat').textContent=fmt(state.results.max,' dBm');$('coverageStat').textContent=fmt(state.results.coverage,'%');$('countStat').textContent=String(state.aps.length);$('cellsStat').textContent=String(validCount);$('calcTime').textContent=`${Math.round(performance.now()-started)} ms`;
 updateLists();render();message('計算完成');
 if(needRec&&$('autoRecommend').checked)scheduleRecommendation();
}
const off=document.createElement('canvas'),offctx=off.getContext('2d');
function rgb(hex){return [1,3,5].map(i=>parseInt(hex.substring(i,i+2),16))}
function color(t){t=clamp(t,0,1);if($('reverse').checked)t=1-t;const stops=[[35,85,175],[34,169,190],[68,190,120],[251,194,64],[235,68,68]];let z=t*4,i=Math.min(3,Math.floor(z)),f=z-i;return stops[i].map((v,j)=>Math.round(v*(1-f)+stops[i+1][j]*f))}
function render(){
 if(!state.rssi)return;let w=W(),h=H();off.width=w;off.height=h;let im=offctx.createImageData(w,h),weak=num('minColor',-100),strong=num('maxColor',-30);if(strong<=weak)strong=weak+1;
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){let i=idx(x,y),k=i*4,m=state.map.wall_map[y][x],c=[18,33,53];if(state.indoor[i]){let v=state.rssi[i];c=Number.isFinite(v)?color((v-weak)/(strong-weak)):[28,42,61]};if(m&&$('showMaterials').checked){let z=rgb(defs[m].color);c=z.map((v,j)=>Math.round(v*.88+c[j]*.12))}if(state.map.forbidden[y][x]&&!m)c=[83,40,65];im.data.set([...c,255],k)}
 offctx.putImageData(im,0,0);ctx.clearRect(0,0,800,800);ctx.save();ctx.translate(state.view.ox,state.view.oy);ctx.scale(state.view.scale,state.view.scale);ctx.imageSmoothingEnabled=false;ctx.drawImage(off,0,0,800,800);
 const cw=800/w,ch=800/h;if($('showGrid').checked&&w<=160){ctx.strokeStyle='#ffffff22';ctx.lineWidth=.5;ctx.beginPath();for(let x=0;x<=w;x++){ctx.moveTo(x*cw,0);ctx.lineTo(x*cw,800)}for(let y=0;y<=h;y++){ctx.moveTo(0,y*ch);ctx.lineTo(800,y*ch)}ctx.stroke()}
 const drawNode=(n,c,kind)=>{let px=(n.x+.5)*cw,py=(n.y+.5)*ch,r=kind==='AP'?9:6;ctx.beginPath();ctx.arc(px,py,r,0,2*Math.PI);ctx.fillStyle=c;ctx.fill();ctx.lineWidth=2;ctx.strokeStyle='#071222';ctx.stroke();ctx.font='bold 12px sans-serif';ctx.fillStyle='#fff';ctx.textAlign='center';ctx.fillText(n.id,px,py-r-7)};
 state.aps.forEach((a,i)=>drawNode(a,apColors[i%apColors.length],'AP'));state.clients.forEach(c=>drawNode(c,'#faf3ba','Client'));
 const suggested=state.recommendation?.recommendation;if(suggested){let px=(suggested.x+.5)*cw,py=(suggested.y+.5)*ch;ctx.strokeStyle='#35e9ff';ctx.lineWidth=3;ctx.setLineDash([7,4]);ctx.beginPath();ctx.arc(px,py,13,0,2*Math.PI);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#c4ffff';ctx.font='bold 12px sans-serif';ctx.fillText('AI 建議',px,py-20)}
 ctx.restore();$('legendStrong').textContent=`${strong} dBm`;$('legendWeak').textContent=`${weak} dBm`;
}
function findHit(x,y){for(const kind of ['aps','clients'])for(const obj of [...state[kind]].reverse())if(Math.hypot(obj.x-x,obj.y-y)<2)return {kind,obj};return null}
function updateLists(){
 const renderList=(kind,id)=>{let target=$(id);target.replaceChildren();state[kind].forEach(a=>{let item=document.createElement('div');item.className='node';let header=document.createElement('div');header.className='row';let text=document.createElement('strong');text.textContent=`${a.id} (${a.x}, ${a.y})`;let del=document.createElement('button');del.textContent='刪除';del.addEventListener('click',()=>{state[kind]=state[kind].filter(n=>n!==a);state.selected=null;invalidate();recalc(true)});header.append(text,del);item.append(header);item.addEventListener('click',()=>select({kind,obj:a}));target.append(item)})};
 renderList('aps','apList');renderList('clients','clientList');$('apCount').textContent=`${state.aps.length} 顆`;$('clientCount').textContent=`${state.clients.length} 個`;
}
function select(hit){state.selected=hit;$('moveSelected').disabled=!hit;if(hit){$('nodeX').value=hit.obj.x;$('nodeY').value=hit.obj.y;$('nodeKind').value=hit.kind==='aps'?'ap':'client';$('coordinateSelection').textContent=`目前選取 ${hit.obj.id}`}else $('coordinateSelection').textContent='尚未選取物件'}
function inspect(x,y){if(!inside(x,y))return;let i=idx(x,y);$('details').textContent=`格點 (${x}, ${y})｜${defs[state.map.wall_map[y][x]].name}｜${state.indoor[i]?'有效室內':'非室內'}｜RSSI：${fmt(state.rssi[i],' dBm')}`}
function invalidate(){requestId++;clearTimeout(recTimer);state.recommendation=null;$('applyRecommendation').disabled=true;$('aiSuggestion').textContent='地圖或參數已變更，建議重新分析。';render()}
function addNode(kind,x,y){if(!valid(x,y)){toast('必須放置在有效室內空格，不能位於牆壁或禁止區');return false}if(kind==='aps'&&state.aps.length>=num('totalAP',4)){toast('已達設定的總 AP 數');return false}let obj=kind==='aps'?{id:`AP${apSerial++}`,x,y}:{id:`C${clientSerial++}`,x,y};state[kind].push(obj);select({kind,obj});invalidate();recalc(kind==='aps');return true}
function loadMap(raw,name='匯入地圖'){
 state.map=readMap(raw);state.aps=[];state.clients=[];state.manual=new Int8Array(W()*H());state.view={scale:1,ox:0,oy:0};state.recommendation=null;buildMask();select(null);$('mapName').textContent=name;$('mapMeta').textContent=`${W()} × ${H()} · ${(W()*.1).toFixed(1)} × ${(H()*.1).toFixed(1)} m`;recalc();toast('地圖已載入')
}
function loadSample(){fetch('assets/example1.json').then(r=>{if(!r.ok)throw Error('HTTP '+r.status);return r.json()}).then(d=>loadMap(d,'example1.json')).catch(()=>toast('範例讀取失敗，請啟動 HTTP 伺服器'))}
function saveJSON(obj,filename){let a=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(obj)],{type:'application/json'}));a.href=url;a.download=filename;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000)}
$('file').addEventListener('change',async e=>{let f=e.target.files?.[0];if(!f)return;try{const d=JSON.parse(await f.text());loadMap(d.map??d,f.name);if(d.aps){for(const a of d.aps){if(valid(a.x,a.y))state.aps.push({...a})}recalc(true)}}catch(err){toast('地圖匯入失敗：'+err.message)}e.target.value=''});
$('sample').onclick=loadSample;$('reset').onclick=()=>{state.aps=[];state.clients=[];select(null);invalidate();recalc(true)};
$('export').onclick=()=>saveJSON({map:state.map,aps:state.aps,clients:state.clients,indoor:[...state.indoor],total_ap:num('totalAP',4)},'rssi-heatmap-project.json');
$('rebuildMask').onclick=()=>{state.manual.fill(0);buildMask();invalidate();recalc(true)};
$('coordinateForm').addEventListener('submit',e=>{e.preventDefault();addNode($('nodeKind').value==='ap'?'aps':'clients',num('nodeX',1),num('nodeY',1))});
$('moveSelected').onclick=()=>{let hit=state.selected;if(!hit)return;let x=num('nodeX',0),y=num('nodeY',0);if(!valid(x,y)){toast('目標不是有效部署位置');return}hit.obj.x=x;hit.obj.y=y;invalidate();recalc(hit.kind==='aps')};
document.querySelectorAll('.tool').forEach(btn=>btn.onclick=()=>{document.querySelectorAll('.tool').forEach(b=>b.classList.remove('active'));btn.classList.add('active');state.tool=btn.dataset.tool});
['power','freq','threshold','maxColor','minColor','showMaterials','showGrid','reverse'].forEach(id=>$(id).addEventListener('change',()=>{if(['maxColor','minColor','showMaterials','showGrid','reverse'].includes(id))render();else{invalidate();recalc(true)}}));
$('totalAP').addEventListener('change',()=>{if(num('totalAP',4)<state.aps.length)$('totalAP').value=state.aps.length;invalidate();scheduleRecommendation()});$('coverageWeight').addEventListener('change',scheduleRecommendation);
for(let id of Object.keys(defs)){const a=document.createElement('div');a.className='material';const sw=document.createElement('span');sw.className='swatch';sw.style.background=defs[id].color;const label=document.createElement('span');label.textContent=defs[id].name;const input=document.createElement('input');input.type='number';input.min='0';input.max='100';input.step='.5';input.value=defs[id].loss;input.dataset.material=id;input.addEventListener('change',()=>{defs[id].loss=clamp(Number(input.value)||0,0,100);invalidate();recalc(true)});a.append(sw,label,input);$('materials').append(a)}
function canvasCoord(e){let rect=canvas.getBoundingClientRect(),cx=(e.clientX-rect.left)*800/rect.width,cy=(e.clientY-rect.top)*800/rect.height,xx=(cx-state.view.ox)/state.view.scale,yy=(cy-state.view.oy)/state.view.scale;return {x:Math.floor(xx/800*W()),y:Math.floor(yy/800*H()),cx,cy}}
canvas.addEventListener('contextmenu',e=>e.preventDefault());
canvas.addEventListener('pointerdown',e=>{canvas.setPointerCapture(e.pointerId);let c=canvasCoord(e);if(e.button===2){state.pan={cx:c.cx,cy:c.cy,ox:state.view.ox,oy:state.view.oy};return}if(!inside(c.x,c.y))return;if(['ap','client'].includes(state.tool)){addNode(state.tool==='ap'?'aps':'clients',c.x,c.y);return}if(['indoor','outdoor'].includes(state.tool)){state.drag={type:'paint',value:state.tool==='indoor'?1:-1};paint(c.x,c.y);return}let hit=findHit(c.x,c.y);if(state.tool==='inspect'){inspect(c.x,c.y);return}select(hit);if(hit)state.drag={type:'node',hit,oldX:hit.obj.x,oldY:hit.obj.y};else inspect(c.x,c.y)});
function paint(x,y){if(!inside(x,y)||state.map.wall_map[y][x])return;let i=idx(x,y);state.manual[i]=state.drag.value;state.indoor[i]=state.drag.value===1?1:0;render()}
canvas.addEventListener('pointermove',e=>{let c=canvasCoord(e);$('coords').textContent=`x: ${c.x} · y: ${c.y}`;if(state.pan){state.view.ox=state.pan.ox+c.cx-state.pan.cx;state.view.oy=state.pan.oy+c.cy-state.pan.cy;render()}else if(state.drag?.type==='paint'){paint(c.x,c.y)}else if(state.drag?.type==='node'&&valid(c.x,c.y)){state.drag.hit.obj.x=c.x;state.drag.hit.obj.y=c.y;render()}});
canvas.addEventListener('pointerup',()=>{if(state.drag){let d=state.drag;state.drag=null;if(d.type==='node'){let changed=d.oldX!==d.hit.obj.x||d.oldY!==d.hit.obj.y;if(changed){invalidate();recalc(d.hit.kind==='aps')}}else{invalidate();recalc(true)}}state.pan=null});
canvas.addEventListener('wheel',e=>{e.preventDefault();let c=canvasCoord(e),s=state.view.scale,newS=clamp(s*(e.deltaY<0?1.14:.88),1,8),ratio=newS/s;state.view.ox=c.cx-(c.cx-state.view.ox)*ratio;state.view.oy=c.cy-(c.cy-state.view.oy)*ratio;state.view.scale=newS;render()},{passive:false});
// GitHub Pages is static; calls go to an independent HTTPS FastAPI endpoint.
// The endpoint is not an API key; never put GROQ_API_KEY in the browser.
const apiParam=new URLSearchParams(location.search).get('api');
let apiBase=(apiParam||localStorage.getItem('rssi_api_base')||'').trim().replace(/\/$/,'');
function validateEndpoint(raw){
 const url=new URL(raw.trim());
 if(url.protocol!=='https:' && !(url.protocol==='http:' && ['localhost','127.0.0.1'].includes(url.hostname)))
   throw Error('請使用 HTTPS 的 ngrok 網址');
 if(url.username||url.password||url.search||url.hash)throw Error('僅輸入後端根網址，不含路徑或參數');
 return url.origin;
}
if(apiBase){try{apiBase=validateEndpoint(apiBase);localStorage.setItem('rssi_api_base',apiBase)}catch{apiBase=''}}
$('apiEndpoint').value=apiBase;
$('saveApiEndpoint').onclick=async()=>{
 try{
  const url=validateEndpoint($('apiEndpoint').value);
  apiBase=url;localStorage.setItem('rssi_api_base',apiBase);
  $('backendStatus').textContent='連線測試中…';
  await health();
 }catch(e){$('backendStatus').textContent='網址錯誤';toast(e.message)}
};
async function post(path,data){
 if(!apiBase)throw new Error('請先輸入 Colab ngrok 後端網址並按「連線」');
 const ctrl=new AbortController(),timer=setTimeout(()=>ctrl.abort(),35000);
 try{
  let res=await fetch(apiBase+path,{method:'POST',headers:{'Content-Type':'application/json','ngrok-skip-browser-warning':'true'},body:JSON.stringify(data),signal:ctrl.signal});
  if(!res.ok){
   let detail='';try{let body=await res.json();detail=typeof body.detail==='string'?body.detail:JSON.stringify(body.detail||body)}catch{detail=await res.text()}
   const err=new Error(detail.slice(0,240)||`HTTP ${res.status}`);err.httpStatus=res.status;throw err;
  }
  return await res.json();
 }catch(err){if(err.name==='AbortError')throw new Error('Groq 請求逾時，請稍後再試');throw err}
 finally{clearTimeout(timer)}
}
function payload(){return {map:state.map,aps:state.aps,clients:state.clients,indoor:[...state.indoor],total_ap:clamp(Math.round(num('totalAP',4)),1,12),power:num('power',20),freq:num('freq',5000),threshold:num('threshold',-60),material_losses:Object.fromEntries(Object.entries(defs).map(([id,d])=>[id,d.loss])),coverage_weight:clamp(num('coverageWeight',70)/100,0,1)}}
function appendChat(role,txt){if(role==='user'||role==='assistant'){chatHistory.push({role,content:txt});if(chatHistory.length>12)chatHistory.shift()}const el=document.createElement('div');el.className=`chat-msg ${role}`;el.textContent=txt;$('chatHistory').append(el);$('chatHistory').scrollTop=$('chatHistory').scrollHeight}
function scheduleRecommendation(){clearTimeout(recTimer);if(!$('autoRecommend').checked)return;recTimer=setTimeout(recommend,850)}
async function recommend(){
  const req=++requestId;
  if(state.aps.length>=num('totalAP',4)){
    $('aiSuggestion').textContent=`已部署 ${state.aps.length} 顆 AP，達到總數上限。`;
    $('applyRecommendation').disabled=true;
    return;
  }
  if(recPending)return;
  recPending=true; $('recommend').disabled=true;
  $('aiSuggestion').textContent='Groq 正在分析 JSON 地圖…';
  $('backendStatus').textContent='Groq 分析中';
  try{
    const result=await post('/api/recommend',payload());
    if(req!==requestId)return;
    state.recommendation=result;
    $('aiSuggestion').textContent=result.message;
    $('applyRecommendation').disabled=!result.recommendation;
    $('backendStatus').textContent=`Groq 已連線`;
    render();
    // 自動推薦只更新推薦欄，不重複塞入聊天室，避免對話歷史變長。
  }catch(err){
    if(req!==requestId)return;
    $('backendStatus').textContent=err.httpStatus ? `Groq/後端錯誤 ${err.httpStatus}` : '網路連線異常';
    $('aiSuggestion').textContent='推薦失敗：'+err.message;
    $('applyRecommendation').disabled=true;
  }finally{recPending=false;$('recommend').disabled=false;if(req!==requestId&&$('autoRecommend').checked)scheduleRecommendation()}
}
$('exportAIJson').onclick=async()=>{
 $('exportAIJson').disabled=true;
 try{
  const data=await post('/api/map-state',payload());
  const blob=new Blob([JSON.stringify(data,null,2)],{type:'application/json'});
  const url=URL.createObjectURL(blob);const a=document.createElement('a');
  a.href=url;a.download='map_state.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 }catch(e){toast('匯出失敗：'+e.message)}finally{$('exportAIJson').disabled=false}
};
$('recommend').onclick=recommend;$('applyRecommendation').onclick=()=>{let p=state.recommendation?.recommendation;if(p)addNode('aps',p.x,p.y)};
$('chatForm').addEventListener('submit',async e=>{e.preventDefault();const msg=$('chatInput').value.trim();if(!msg)return;appendChat('user',msg);$('chatInput').value='';try{const r=await post('/api/chat',{...payload(),message:msg,recommendation:state.recommendation,history:chatHistory.slice(0,-1)});appendChat('assistant',r.reply)}catch(err){appendChat('assistant','回覆失敗：'+err.message)}});
async function health(){
 if(!apiBase){$('backendStatus').textContent='請設定後端網址';return}
 try{
  const r=await fetch(apiBase+'/api/health',{headers:{'ngrok-skip-browser-warning':'true'},signal:AbortSignal.timeout(8000)});
  if(!r.ok)throw Error('HTTP '+r.status);
  const j=await r.json();
  $('backendStatus').textContent=j.llm_enabled?('Groq · '+j.model):'後端正常／尚未設定 Groq Key';
 }catch(e){$('backendStatus').textContent='後端未連線';toast('無法連線：確認 Colab 持續運行、ngrok 網址及 CORS 設定')}
}
loadMap({id:0,width:100,height:100,wall_map:Array.from({length:100},(_,y)=>Array.from({length:100},(_,x)=>x===0||x===99||y===0||y===99?10:0)),forbidden:Array.from({length:100},()=>Array(100).fill(0))},'空白地圖');loadSample();health();
