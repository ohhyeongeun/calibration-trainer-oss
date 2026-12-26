'use strict';
const C=globalThis.Calibration;
const $=id=>document.getElementById(id);
const E=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e;};
const append=(p,...children)=>{p.append(...children);return p;};
const empty=()=>({version:1,rows:[]});
let db=null, data=empty(), revision=0, restoring=null, busy=false, ready=false;
const message=text=>{$('notice').textContent=text;};
const kst=new Intl.DateTimeFormat('ko-KR',{dateStyle:'medium',timeStyle:'short',timeZone:'Asia/Seoul'});
const kstDate=new Intl.DateTimeFormat('sv-SE',{year:'numeric',month:'2-digit',day:'2-digit',timeZone:'Asia/Seoul'});
const today=()=>kstDate.format(new Date());
const n3=x=>x===null?'—':x.toFixed(3);
const pc=x=>x===null?'—':(100*x).toFixed(1)+'%';
function askOpen(){
  return new Promise((resolve,reject)=>{
    if(!globalThis.indexedDB)return reject(new Error('이 브라우저에 로컬 저장소가 없습니다.'));
    const r=indexedDB.open('calibration-notebook',1);
    r.onupgradeneeded=()=>r.result.createObjectStore('state');
    r.onerror=()=>reject(r.error);
    r.onblocked=()=>reject(new Error('다른 창에서 저장소를 사용 중입니다.'));
    r.onsuccess=()=>resolve(r.result);
  });
}
function readState(){
  return new Promise((resolve,reject)=>{
    const r=db.transaction('state').objectStore('state').get('journal');
    r.onsuccess=()=>{try{
      const v=r.result;
      if(v!==undefined&&(!Number.isSafeInteger(v.rev)||v.rev<1))throw new Error('저장 버전 오류');
      resolve(v?{rev:v.rev,data:C.validate(v.data)}:{rev:0,data:empty()});
    }catch(e){reject(e);}};
    r.onerror=()=>reject(r.error);
  });
}
function saveState(next){
  if(!db)return Promise.resolve(revision);
  return new Promise((resolve,reject)=>{
    const t=db.transaction('state','readwrite'), s=t.objectStore('state');
    const old=s.get('journal');let reason;
    old.onsuccess=()=>{if((old.result?.rev??0)!==revision){
      reason=new Error('다른 창에서 기록을 바꿨습니다. 새로고침한 뒤 다시 시도하세요.');t.abort();return;
    }s.put({rev:revision+1,data:next},'journal');};
    t.oncomplete=()=>resolve(revision+1);
    t.onabort=()=>reject(reason||t.error||new Error('기록을 저장하지 못했습니다.'));
    t.onerror=()=>{reason=reason||new Error('브라우저 저장에 실패했습니다.');};
  });
}
async function change(mutator,ok,onDone){
  if(!ready||busy)return;
  busy=true;
  try{
    const draft=structuredClone(data);
    mutator(draft.rows);
    const clean=C.validate(draft);
    revision=await saveState(clean);
    data=clean; render();
    message(ok+(db?'':' 현재 세션에만 남습니다. JSON으로 백업하세요.'));
    onDone?.();
  }catch(e){message(e.message||'변경 실패');}
  finally{busy=false;}
}
function control(label,element){return append(E('label',label),element);}
function input(name,props){const e=E('input');e.name=name;Object.assign(e,props);return e;}
function button(text,action){
  const b=E('button',text);b.type='button';if(action)b.addEventListener('click',action);return b;
}
function details(label,child){return append(E('details'),E('summary',label),child);}
function submitForm(parent,cb){
  parent.addEventListener('submit',e=>{e.preventDefault();cb(new FormData(parent));});
  return parent;
}
function value(form,key){return String(form.get(key)??'');}
function rowUpdate(draft,id,fn){
  const r=draft.find(x=>x.id===id);
  if(!r)throw new Error('문항을 찾을 수 없습니다.');
  fn(r);
}
function focusRow(id){document.getElementById('record-'+id)?.focus();}
function draw(m){
  const plot=$('plot');plot.replaceChildren();
  if(!m.n)return;
  const svgNS='http://www.w3.org/2000/svg';
  const el=(tag,a)=>{const x=document.createElementNS(svgNS,tag);for(const [k,v] of Object.entries(a))x.setAttribute(k,v);return x;};
  const svg=el('svg',{viewBox:'0 0 280 256',role:'img','aria-label':'예측 확률 대비 실제 발생 빈도 산점도. 숫자는 아래 구간별 표에서도 볼 수 있습니다.'});
  const add=(t,a,label)=>{const x=el(t,a);if(label)x.textContent=label;svg.append(x);};
  const axis={stroke:'#657b77','stroke-width':1};
  add('line',{x1:43,y1:213,x2:243,y2:213,...axis});add('line',{x1:43,y1:213,x2:43,y2:13,...axis});
  add('line',{x1:43,y1:213,x2:243,y2:13,stroke:'#8f4f24','stroke-width':2,'stroke-dasharray':'6 4'});
  add('text',{x:42,y:231,'text-anchor':'middle','font-size':12},'0%');
  add('text',{x:243,y:231,'text-anchor':'middle','font-size':12},'100%');
  add('text',{x:143,y:249,'text-anchor':'middle','font-size':13},'평균 예측 확률');
  add('text',{x:3,y:17,'font-size':11},'100%');
  add('text',{x:15,y:135,transform:'rotate(-90 15 135)','font-size':13},'실제 발생 빈도');
  for(const b of m.bins)if(b.n)add('circle',{cx:43+200*b.p,cy:213-200*b.o,r:Math.min(11,4+Math.sqrt(b.n)),fill:'#075f4e',stroke:'#fff','stroke-width':1.4});
  plot.append(svg);
}
function renderStats(){
  const m=C.summarize(data.rows);const out=$('metrics');out.replaceChildren();
  for(const [name,v] of [['최종 브라이어',n3(m.mean)],['시간가중 브라이어',n3(m.weighted)],['50% 대비 개선율',pc(m.skill)],['교정 오차 (ECE)',pc(m.ece)]]){
    const box=append(E('div',name),E('strong',v));box.className='score';out.append(box);
  }
  $('sample').textContent=m.n===0?'아직 채점할 문항이 없습니다. 판정 불가 문항은 통계에 들어가지 않습니다.':
    '해결 '+m.n+'건 · 시간가중 '+m.wn+'건'+(m.n<50?' · 표본 부족: 50건 미만이므로 교정 곡선은 참고용입니다.':' · 상관된 문항과 선택 편향에 유의하세요.');
  const b=$('bins');b.replaceChildren();
  for(const x of m.bins){const lo=x.i*10,hi=lo+10;const h=E('th',x.i===9?'90–100%':'['+lo+', '+hi+')%');h.scope='row';
    b.append(append(E('tr'),h,E('td',x.n),E('td',pc(x.p)),E('td',pc(x.o))));}
  draw(m);
}
function makeUpdate(r){
  const f=E('form'),p=input('p',{type:'number',min:'0',max:'100',step:'1',required:true,value:r.updates.at(-1).p});
  const a=input('against',{required:true,maxLength:240});
  append(f,control('새 확률 (%)',p),control('지금 판단이 틀릴 수 있는 이유',a),E('button','확률 갱신'));
  return details('확률 갱신',submitForm(f,d=>{
    void change(rows=>rowUpdate(rows,r.id,x=>{
      if(x.decision||Date.now()>=C.end(x.due))throw new Error('해결되었거나 마감된 예측은 갱신할 수 없습니다.');
      x.updates.push({at:Date.now(),p:Number(value(d,'p')),against:value(d,'against')});
    }),'갱신 기록을 추가했습니다.',()=>focusRow(r.id));
  }));
}
function makeDecision(r){
  const f=E('form'),result=E('select');result.name='result';result.required=true;
  for(const [v,label] of [['','결과를 고르세요'],['1','예'],['0','아니오'],['void','판정 불가']]){
    const o=E('option',label);o.value=v;result.append(o);
  }
  append(f,control('관측된 결과',result),control('결과의 근거 또는 판정 불가 이유',input('evidence',{required:true,maxLength:450})),
    E('p','한번 해결하면 확률을 더 바꿀 수 없습니다. 결과를 확인한 뒤 저장하세요.'),E('button','결과 확정'));
  return details('해결 결과 기록',submitForm(f,d=>{
    const raw=value(d,'result');
    void change(rows=>rowUpdate(rows,r.id,x=>{
      if(x.decision)throw new Error('이미 해결된 문항입니다.');
      if(!['0','1','void'].includes(raw))throw new Error('결과를 선택하세요.');
      x.decision={at:Date.now(),result:raw==='void'?'void':Number(raw),evidence:value(d,'evidence')};
    }),'결과를 기록했습니다.',()=>focusRow(r.id));
  }));
}
function makeReview(r){
  const f=E('form'),tag=E('select');tag.name='tag';
  for(const val of C.TAGS){const o=E('option',val);o.value=val;tag.append(o);}
  if(r.review)tag.value=r.review.tag;
  append(f,control('오차 원인',tag),control('다음에 적용할 교훈 한 줄',input('note',{maxLength:240,required:true,value:r.review?.note??''})),E('button','복기 저장'));
  return details(r.review?'복기 수정':'사후 복기',submitForm(f,d=>{
    void change(rows=>rowUpdate(rows,r.id,x=>{x.review={tag:value(d,'tag'),note:value(d,'note')};}),'교훈을 저장했습니다.',()=>focusRow(r.id));
  }));
}
function renderRecords(){
  const filter=$('filter').value,target=$('records');target.replaceChildren();
  $('count').textContent='('+data.rows.length+')';
  const matches=r=>{
    const m=C.metrics(r);
    switch(filter){
      case 'open':return !r.decision;
      case 'miss':return m!==null&&m.last>=.36-1e-12;
      case 'review':return m!==null&&!r.review;
      case 'void':return r.decision?.result==='void';
      default:return true;
    }
  };
  const list=data.rows.filter(matches).reverse();
  if(!list.length){target.append(E('p','이 목록에 표시할 예측이 없습니다.'));return;}
  for(const r of list){
    const box=E('article');box.className='record';
    const title=E('h3',r.question);title.id='record-'+r.id;title.tabIndex=-1;
    const last=r.updates.at(-1),m=C.metrics(r);
    const label=r.decision?(r.decision.result==='void'?'판정 불가':r.decision.result?'결과: 예':'결과: 아니오'):(Date.now()>=C.end(r.due)?'마감 · 결과 대기':'미해결');
    append(box,title,E('p',label+' · '+r.due+' 마감 (KST) · 최종 예측 '+last.p+'%'),
      E('p','해결 기준: '+r.criteria),E('p','반증 사유: '+last.against));
    if(m)box.append(E('p','최종 브라이어 '+n3(m.last)+' · 시간가중 '+n3(m.weighted)));
    if(r.decision)box.append(E('p','판정 근거: '+r.decision.evidence));
    if(r.review)box.append(E('p','복기: '+r.review.tag+' · '+r.review.note));
    const h=E('ol');for(const u of r.updates)h.append(E('li',kst.format(u.at)+' · '+u.p+'% · '+u.against));
    box.append(details('예측 이력 '+r.updates.length+'건',h));
    if(!r.decision){if(Date.now()<C.end(r.due)&&r.updates.length<C.MAX_UPDATES)box.append(makeUpdate(r));box.append(makeDecision(r));}
    else if(m)box.append(makeReview(r));
    target.append(box);
  }
}
function render(){renderStats();renderRecords();$('json').disabled=!ready;$('csv').disabled=!ready;}
function download(name,bytes,type){
  const url=URL.createObjectURL(new Blob([bytes],{type}));
  const a=E('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),30000);
}
function resetImport(){$('import').value='';$('importCheck').hidden=true;restoring=null;}
submitForm($('new'),d=>{
  const f=$('new');
  const id=globalThis.crypto?.randomUUID?.()??('r'+Date.now()+'-'+Math.floor(Math.random()*1e12));
  void change(rows=>{
    if(rows.length>=C.MAX_RECORDS)throw new Error('최대 1,000건입니다. 먼저 JSON으로 백업하세요.');
    rows.push({id,question:value(d,'question'),criteria:value(d,'criteria'),due:value(d,'due'),
      updates:[{at:Date.now(),p:Number(value(d,'p')),against:value(d,'against')}],decision:null,review:null});
  },'새 예측을 기록했습니다.',()=>{f.reset();$('due').min=$('due').value=today();$('question').focus();});
});
$('filter').addEventListener('change',renderRecords);
$('json').addEventListener('click',()=>download('calibration-'+today()+'.json',JSON.stringify(data,null,2),'application/json'));
$('csv').addEventListener('click',()=>download('calibration-'+today()+'.csv',C.csv(data.rows),'text/csv;charset=utf-8'));
$('import').addEventListener('change',async e=>{
  const file=e.target.files?.[0];restoring=null;$('importCheck').hidden=true;
  if(!file||!ready)return;
  try{
    if(file.size>35_000_000)throw new Error('35 MB보다 큰 백업은 가져올 수 없습니다.');
    const loaded=C.validate(JSON.parse(await file.text()));
    if(e.target.files?.[0]!==file)return;
    restoring=loaded;
    $('importSummary').textContent='현재 '+data.rows.length+'건을 백업 '+loaded.rows.length+'건으로 교체합니다. 필요하면 먼저 JSON을 저장하세요.';
    $('importCheck').hidden=false;$('replace').focus();
  }catch{if(e.target.files?.[0]===file){resetImport();message('이 백업을 읽을 수 없습니다. 현재 기록은 그대로입니다.');}}
});
$('replace').addEventListener('click',()=>{if(restoring){const copy=restoring;
  void change(rows=>{rows.length=0;rows.push(...copy.rows);},'백업을 불러왔습니다.',()=>{resetImport();$('import').focus();});}});
$('cancelImport').addEventListener('click',()=>{resetImport();$('import').focus();message('가져오기를 취소했습니다.');});
(async function start(){
  $('new').querySelector('button').disabled=true;
  try{db=await askOpen();const v=await readState();revision=v.rev;data=v.data;
    $('storage').textContent='브라우저 안에만 저장합니다. 캐시나 사이트 데이터를 지우기 전에 JSON으로 백업하세요.';
  }catch{if(db)db.close();db=null;$('storage').textContent='이 브라우저에서 영구 저장을 열 수 없어 현재 창에서만 작동합니다. 닫기 전에 JSON으로 백업하세요.';}
  ready=true;$('due').min=$('due').value=today();$('new').querySelector('button').disabled=false;render();
}());
