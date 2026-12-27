(function(root){
  'use strict';
  const TAGS=['기준율 무시','정보 갱신 지연','모호한 해결 기준','표본 부족','기타'];
  const MAX_RECORDS=1000,MAX_UPDATES=300;
  function fail(msg){throw new Error(msg);}
  function str(x,max,optional=false){
    if(typeof x!=='string') fail('문자 입력값이 잘못되었습니다.');
    const t=x.trim();if(t.length>max||(!optional&&!t.length)) fail('입력 길이를 확인하세요.');return t;
  }
  function end(d){
    if(typeof d!=='string'||!/^\d{4}-\d{2}-\d{2}$/.test(d))fail('마감일 형식은 YYYY-MM-DD입니다.');
    const t=Date.parse(d+'T00:00:00.000Z');
    if(!Number.isFinite(t)||new Date(t).toISOString().slice(0,10)!==d)fail('실제 달력에 있는 날짜를 입력하세요.');
    // Exclusive KST deadline: midnight after the named day.
    return t+15*3600000;
  }
  function stamp(x){if(!Number.isSafeInteger(x)||x<0||x>8640000000000000)fail('시간 기록이 잘못되었습니다.');return x;}
  function pct(x){if(!Number.isInteger(x)||x<0||x>100)fail('확률은 0부터 100까지의 정수입니다.');return x;}
  function makeUpdate(at,p,against){return {at:stamp(at),p:pct(p),against:str(against,240)};}
  function cleanRow(r){
    if(!r||typeof r!=='object'||Array.isArray(r))fail('문항 구조가 잘못되었습니다.');
    const id=str(r.id,90),question=str(r.question,160),criteria=str(r.criteria,450);
    if(!/^[A-Za-z0-9_-]+$/.test(id))fail('문항 ID가 잘못되었습니다.');
    const due=r.due;const cutoff=end(due);
    if(!Array.isArray(r.updates)||!r.updates.length||r.updates.length>MAX_UPDATES)fail('확률 갱신 기록의 수가 잘못되었습니다.');
    let prev=-1;
    const updates=r.updates.map(q=>{if(!q||typeof q!=='object')fail('갱신 기록이 잘못되었습니다.');
      const u=makeUpdate(q.at,q.p,q.against);if(u.at<=prev||u.at>=cutoff)fail('갱신은 시간순이고 마감 전이어야 합니다.');prev=u.at;return u;});
    let decision=null,review=null;
    if(r.decision!==null){
      const q=r.decision;if(!q||![0,1,'void'].includes(q.result))fail('해결 결과가 잘못되었습니다.');
      const at=stamp(q.at);if(at<=prev)fail('해결 시각은 마지막 예측 이후여야 합니다.');
      decision={at,result:q.result,evidence:str(q.evidence,450)};
    }
    if(r.review!==null){
      if(!decision||decision.result==='void'||!r.review||!TAGS.includes(r.review.tag))fail('복기 데이터가 잘못되었습니다.');
      review={tag:r.review.tag,note:str(r.review.note,240)};
    }
    return {id,question,criteria,due,updates,decision,review};
  }
  function validate(root){
    if(!root||root.version!==1||!Array.isArray(root.rows)||root.rows.length>MAX_RECORDS)fail('지원하지 않는 백업 형식 또는 너무 많은 문항입니다.');
    const rows=root.rows.map(cleanRow);
    if(rows.reduce((n,r)=>n+r.updates.length,0)>20000)fail('전체 갱신 기록은 20,000건까지 저장할 수 있습니다.');
    if(new Set(rows.map(x=>x.id)).size!==rows.length)fail('중복 문항 ID가 있습니다.');
    return {version:1,rows};
  }
  function score(p,o){if(o!==0&&o!==1)fail('이진 결과만 채점할 수 있습니다.');return (pct(p)/100-o)**2;}
  function metrics(r){
    if(!r.decision||r.decision.result==='void')return null;
    const o=r.decision.result,u=r.updates,limit=Math.min(r.decision.at,end(r.due));
    let sum=0,duration=0;
    for(let i=0;i<u.length;i++){
      const dt=Math.max(0,(i+1<u.length?Math.min(u[i+1].at,limit):limit)-u[i].at);
      sum+=dt*score(u[i].p,o);duration+=dt;
    }
    return {last:score(u[u.length-1].p,o),weighted:duration?sum/duration:null,p:u[u.length-1].p/100,o};
  }
  function summarize(rows){
    const scored=rows.map(metrics).filter(Boolean);
    const buckets=Array.from({length:10},(_,i)=>({i,n:0,sumP:0,sumO:0}));
    let sum=0,weighted=0,wn=0;
    for(const s of scored){sum+=s.last;if(s.weighted!==null){weighted+=s.weighted;wn++;}
      const b=buckets[Math.min(9,Math.floor(Math.round(s.p*100)/10))];b.n++;b.sumP+=s.p;b.sumO+=s.o;}
    const n=scored.length, mean=n?sum/n:null;
    const bins=buckets.map(({i,n:count,sumP,sumO})=>({i,n:count,p:count?sumP/count:null,o:count?sumO/count:null}));
    return {n,mean,skill:n?1-mean/.25:null,weighted:wn?weighted/wn:null,wn,bins,
      ece:n?bins.reduce((a,b)=>a+(b.n?b.n*Math.abs(b.p-b.o):0),0)/n:null};
  }
  function csv(rows){
    const q=x=>{let s=String(x??'');if(/^\s*[=+@-]|^[\t\r\n]/.test(s))s="'"+s;return '"'+s.replace(/"/g,'""')+'"';};
    const fields=['id','질문','해결 기준','마감일(KST)','예측시각(UTC)','확률(%)','반증 사유','결과','해결시각(UTC)','결과 근거','최종 브라이어','시간가중 브라이어','복기 태그','복기'];
    const lines=[fields.map(q).join(',')];
    for(const r of rows){const m=metrics(r);for(const u of r.updates){
      lines.push([r.id,r.question,r.criteria,r.due,new Date(u.at).toISOString(),u.p,u.against,
        r.decision?.result,r.decision?new Date(r.decision.at).toISOString():'',r.decision?.evidence,m?.last,m?.weighted,r.review?.tag,r.review?.note].map(q).join(','));
    }}
    return '\uFEFF'+lines.join('\r\n')+'\r\n';
  }
  const api={TAGS,MAX_RECORDS,MAX_UPDATES,end,cleanRow,validate,score,metrics,summarize,csv};
  if(typeof module==='object'&&module.exports)module.exports=api;else root.Calibration=api;
}(globalThis));
