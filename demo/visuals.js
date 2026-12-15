/* Dependency-free perspective rendering; coordinates come from real CLIP embeddings. */
(() => {
  const el=id=>document.getElementById(id),canvas=el('semantic-space'),ctx=canvas.getContext('2d');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
  let space=null,yaw=.55,pitch=.23,zoom=1,orbit=!reduced,drag=null,hover=null,points=[],width=1,height=1;
  let frames=[],timer=null,current=0,lastTokens=[],lastTime=0,visible=true;
  const nodes=[...document.querySelectorAll('.pipeline-node')];
  function stage(name){
    const index={image:0,load:0,clip:1,retrieval:2,fusion:3,visual:3,diffusion:4,caption:5}[name];
    if(index===undefined)return;
    nodes.forEach((n,i)=>{n.classList.toggle('active',i===index);n.classList.toggle('done',i<index);});
  }
  function resize(){const r=canvas.getBoundingClientRect();width=r.width;height=r.height;const d=Math.min(devicePixelRatio||1,2);canvas.width=Math.round(width*d);canvas.height=Math.round(height*d);ctx.setTransform(d,0,0,d,0,0);}
  new ResizeObserver(resize).observe(canvas);
  function project(v){
    const a=v[0]*Math.cos(yaw)+v[2]*Math.sin(yaw),b=-v[0]*Math.sin(yaw)+v[2]*Math.cos(yaw);
    const y=v[1]*Math.cos(pitch)-b*Math.sin(pitch),z=v[1]*Math.sin(pitch)+b*Math.cos(pitch);
    const scale=3.5/(3.5-z),size=Math.min(width,height)*.37*zoom;
    return {x:width/2+a*size*scale,y:height/2-y*size*scale,z,scale};
  }
  function line(a,b,color,lineWidth=1){const p=project(a),q=project(b);ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(q.x,q.y);ctx.strokeStyle=color;ctx.lineWidth=lineWidth;ctx.stroke();}
  function draw(time){
    const dt=Math.min((time-lastTime)||16,50);lastTime=time;
    if(orbit&&!drag&&!hover&&visible)yaw+=dt*.000085;
    if(visible){
      ctx.clearRect(0,0,width,height);
      const glow=ctx.createRadialGradient(width/2,height/2,5,width/2,height/2,Math.max(width,height)*.55);
      glow.addColorStop(0,'rgba(44,117,130,.10)');glow.addColorStop(1,'rgba(10,25,40,0)');ctx.fillStyle=glow;ctx.fillRect(0,0,width,height);
      for(let axis=0;axis<3;axis++){
        let prior=null;for(let i=0;i<=80;i++){const angle=i/80*Math.PI*2,v=[0,0,0];v[(axis+1)%3]=Math.cos(angle)*1.05;v[(axis+2)%3]=Math.sin(angle)*1.05;if(prior)line(prior,v,'rgba(70,124,146,.15)');prior=v;}
      }
      for(let i=-4;i<=4;i++){line([-1,-.7,i*.25],[1,-.7,i*.25],'rgba(48,93,117,.13)');line([i*.25,-.7,-1],[i*.25,-.7,1],'rgba(48,93,117,.13)');}
      points=[];
      if(space){
        space.neighbors.forEach(n=>line(space.query,n.xyz,hover&&hover.rank===n.rank?'rgba(135,255,218,.85)':'rgba(100,230,195,.25)',hover&&hover.rank===n.rank?1.5:1));
        const all=space.background.map(v=>({...project(v),kind:'bank'}));
        space.neighbors.forEach(n=>all.push({...project(n.xyz),...n,kind:'match'}));
        all.push({...project(space.query),kind:'query'});all.sort((a,b)=>a.z-b.z);
        for(const p of all){
          const color=p.kind==='query'?'#bba5ff':p.kind==='match'?'#7df2d5':'#56849e';
          const r=(p.kind==='bank'?1.3:p.kind==='query'?5:3.5)*p.scale;
          ctx.globalAlpha=p.kind==='bank'?.3+(p.z+1)*.15:1;
          if(p.kind!=='bank'){ctx.shadowBlur=p.kind==='query'?20:12;ctx.shadowColor=color;}
          ctx.beginPath();ctx.arc(p.x,p.y,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();ctx.shadowBlur=0;ctx.globalAlpha=1;
          if(p.kind==='query'){ctx.beginPath();ctx.arc(p.x,p.y,10*p.scale,0,Math.PI*2);ctx.strokeStyle='#bba5ff50';ctx.lineWidth=1;ctx.stroke();ctx.fillStyle='#c5b6ee';ctx.font='9px -apple-system,sans-serif';ctx.fillText('YOUR IMAGE',p.x+14,p.y+3);}
          if(p.kind==='match'){ctx.fillStyle='#92cabb';ctx.font='9px monospace';ctx.fillText(String(p.rank),p.x+7,p.y-5);points.push(p);}
        }
      }
    }
    requestAnimationFrame(draw);
  }
  new IntersectionObserver(entries=>{visible=entries[0].isIntersecting;}).observe(canvas);
  function showNeighbor(n){hover=n;el('space-tooltip').hidden=!n;if(n)el('space-tooltip').textContent=`Match ${n.rank} · cosine ${n.cosine.toFixed(3)} — ${n.caption}`;}
  canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{
    if(drag){yaw+=(e.clientX-drag.x)*.008;pitch=Math.max(-1.35,Math.min(1.35,pitch+(e.clientY-drag.y)*.008));drag={x:e.clientX,y:e.clientY};showNeighbor(null);return;}
    const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;
    showNeighbor(points.find(p=>Math.hypot(p.x-x,p.y-y)<14)||null);
  });
  canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
  canvas.addEventListener('pointerleave',()=>{if(!drag)showNeighbor(null);});
  canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.55,Math.min(1.9,zoom-e.deltaY*.001));},{passive:false});
  canvas.addEventListener('keydown',e=>{if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','-','='].includes(e.key)){e.preventDefault();if(e.key==='ArrowLeft')yaw-=.12;if(e.key==='ArrowRight')yaw+=.12;if(e.key==='ArrowUp')pitch=Math.max(-1.35,pitch-.12);if(e.key==='ArrowDown')pitch=Math.min(1.35,pitch+.12);if(['+','='].includes(e.key))zoom=Math.min(1.9,zoom+.1);if(e.key==='-')zoom=Math.max(.55,zoom-.1);}});
  el('rotate-space').addEventListener('click',()=>{orbit=!orbit;el('rotate-space').textContent=orbit?'Pause orbit':'Resume orbit';el('rotate-space').setAttribute('aria-pressed',String(orbit));});
  el('reset-space').addEventListener('click',()=>{yaw=.55;pitch=.23;zoom=1;showNeighbor(null);});
  if(reduced){el('rotate-space').textContent='Resume orbit';el('rotate-space').setAttribute('aria-pressed','false');}
  function stopReplay(){clearInterval(timer);timer=null;el('replay-trace').textContent='▶ Replay';}
  function showFrame(index,label='Recorded'){
    if(!frames.length)return;current=Math.min(index,frames.length-1);const frame=frames[current];
    const tokens=frame.tokens.map((word,i)=>{const t=document.createElement('span');t.className=`token${frame.mask[i]?' masked':''}${lastTokens[i]!==word?' changed':''}`;t.textContent=frame.mask[i]?'···':word;t.title=frame.mask[i]?'Masked token':word;return t;});
    el('token-trace').replaceChildren(...tokens);lastTokens=[...frame.tokens];
    el('trace-counter').textContent=`${frame.resolved} / ${frame.total} tokens`;
    el('trace-slider').value=current;el('trace-slider').setAttribute('aria-valuetext',`State ${current}: ${frame.resolved} of ${frame.total} tokens resolved`);
    el('trace-state').textContent=label;el('viz-live').textContent=label==='Live'?'Live inference':label==='Replay'?'Recorded replay':'Trace ready';
  }
  function replay(){stopReplay();if(!frames.length)return;showFrame(0,'Replay');el('replay-trace').textContent='Ⅱ Pause';timer=setInterval(()=>{if(current>=frames.length-1){stopReplay();el('trace-state').textContent='Complete';el('viz-live').textContent='Trace ready';return;}showFrame(current+1,'Replay');},650);}
  el('replay-trace').addEventListener('click',()=>{if(timer){stopReplay();el('trace-state').textContent='Paused';el('viz-live').textContent='Replay paused';}else replay();});
  el('trace-slider').addEventListener('input',()=>{stopReplay();showFrame(Number(el('trace-slider').value),'Scrubbing');});
  function reset(){stopReplay();frames=[];lastTokens=[];space=null;showNeighbor(null);el('space-empty').hidden=false;el('viz-live').textContent='Awaiting image';el('token-trace').replaceChildren();const p=document.createElement('span');p.className='trace-placeholder';p.textContent='Denoising steps will appear here.';el('token-trace').append(p);el('trace-counter').textContent='— / —';el('trace-state').textContent='Waiting';el('replay-trace').disabled=true;el('trace-slider').disabled=true;el('trace-slider').max=0;el('trace-slider').value=0;nodes.forEach(n=>n.classList.remove('active','done','skipped'));el('projection-note').textContent='Coordinates appear after real inference. A 3D projection is a simplified view of the full 512-dimensional CLIP space.';}
  function event(e){
    if(e.type==='stage'){stage(e.stage);el('viz-live').textContent='Live inference';}
    if(e.type==='retrieval'){space=e.space;el('space-empty').hidden=true;el('projection-note').textContent=`PCA projection · ${(space.explained_variance*100).toFixed(1)}% of sampled variance retained. Retrieval uses full 512D cosine similarity.${e.used_for_conditioning?'':' Context shown for exploration; visual-only does not use it.'}`;nodes[2].classList.toggle('skipped',!e.used_for_conditioning);}
    if(e.type==='denoising'){stage('diffusion');frames.push(e.frame);el('trace-slider').max=frames.length-1;showFrame(frames.length-1,'Live');}
  }
  function finish(data){frames=data.denoising_trace||frames;space=data.embedding_space||space;el('space-empty').hidden=!!space;el('trace-slider').max=Math.max(0,frames.length-1);el('trace-slider').disabled=!frames.length;el('replay-trace').disabled=!frames.length;stage('caption');if(frames.length){showFrame(frames.length-1,'Complete');if(!reduced)replay();}}
  window.CaptionViz={reset,event,finish,stage,neighbor:rank=>showNeighbor(space?.neighbors.find(n=>n.rank===rank)||null)};
  requestAnimationFrame(draw);
})();
