/* Depth Desk. Coordinates in this file are CSS pixels or native zero-based indices. */
"use strict";
(async () => {
  const el = id => document.getElementById(id);
  const map = el("map"), mini = el("overview"), chart = el("profile");
  const paper = "#090d10", tick = "#aabcc4", teal = "#79dfc1", amber = "#ffb47e";
  const clamp = (n, lo, hi) => Math.min(hi, Math.max(lo, n));
  const fmt = n => n.toLocaleString("en-US");
  function announce(id,text) {
    const element=el(id);
    if(element.textContent!==text)element.textContent=text;
  }
  const status=text=>announce("status",text);
  let regions;
  const retrieve = async (url, signal) => {
    const r = await fetch(url, {credentials: "omit", signal, cache: "no-store"});
    if (!r.ok || (regions && r.headers.get("X-Depth-Region")!==regions.name))
      throw new Error("unavailable");
    return r;
  };
  if(el("regions")){
    document.querySelector("main").inert=true;
    const r=await retrieve("./regions"),index=await r.json();
    const active=index.regions[index.active]?.bundle;
    if(index.format!=="hecate-rows-roi-v1" || !Number.isInteger(index.active) ||
       !active || !location.pathname.endsWith("/"+active+"/") ||
       r.headers.get("X-Depth-Region")!==active ||
       index.regions.some((row,i)=>row.bundle!=="region-"+String(i+1).padStart(4,"0")))
      throw new Error("Wrong region");
    regions=regionNavigator(index);
  }
  const info = await (await retrieve("./info")).json();
  regions?.verify(info);
  const [N,H,W] = info.shape_zyx, [lo,hi] = info.evaluated_z_interval;
  let X = Math.floor(W/2), Y = Math.floor(H/2), Z = Math.floor(N/2);
  if(regions)[X,Y,Z]=regions.start;
  let cx = W/2, cy = H/2, zoom = 0, fit = 0, atFit = true;
  let overview, layer, point, probeRequest, tileRequest, frame, timer, notice;
  let mapBusy = true, mapFailed = false, pointFailed = false;
  let copyId = 0, feedback = "";
  const zBox = el("zInput");
  document.body.dataset.ready = "no";
  el("mode").textContent = info.generated ? "Generated demo" : "Local bundle";
  el("source").textContent = info.generated ? "Invented values" : "Paired output";
  el("originNote").textContent = (info.generated ? "Generated scores" : "Bundle scores")+" · 0–255";
  if(regions && !info.generated){
    el("mode").textContent="Local regions";
    el("originNote").textContent="Bundle scores · 0–255";
  }
  el("dimensions").textContent = fmt(W)+" × "+fmt(H)+" · "+N+" planes · Render spacing "+
    info.sampling_um+" µm · "+(info.reverse_z?"Input order restored":"Input order");
  for (const [id,n] of [["x",W],["y",H],["z",N],["zInput",N]]) {
    el(id).min = 0;
    el(id).max = n-1;
  }
  zBox.value=Z;
  el("rangeNote").textContent="Scored Z "+lo+"–"+(hi-1);
  const pending=()=>el("x").valueAsNumber!==X||el("y").valueAsNumber!==Y;
  const validZ=()=>Number.isInteger(zBox.valueAsNumber)&&zBox.valueAsNumber>=0&&zBox.valueAsNumber<N;
  function clearCopy() {
    ++copyId;
    clearTimeout(notice);
    feedback="";
  }
  for(const id of ["x","y","zInput"]) el(id).addEventListener("input",()=>{
    clearCopy();
    ready();
  });
  function ready() {
    const draft = zBox.valueAsNumber!==Z;
    const ok = !pointFailed && !mapFailed && point && !mapBusy;
    document.body.dataset.ready = ok ? "yes" : "no";
    const xyDraft = pending();
    regions?.update(X,Y,Z,xyDraft||draft,!!point&&!pointFailed&&!mapFailed);
    el("copy").disabled = !point || xyDraft || mapFailed || draft || !!regions?.copyBlocked();
    el("coordNote").classList.toggle("draft",xyDraft);
    announce("coordNote",xyDraft?"XY draft · Inspect to apply · Esc resets":"In fields · Enter applies · Esc cancels");
    zBox.setAttribute("aria-invalid",String(!validZ()));
    announce("depthNote",!validZ()?"Whole Z from 0 to "+(N-1)+" · Esc resets":
      draft?"Z draft · Enter to apply · Esc to reset":"");
    announce("mapError",mapFailed?"Map unavailable · retry Fit":"");
    if (pointFailed) status("Point read failed. Check the bundle and retry Inspect.");
    else if (mapFailed) status("Map read failed. Press Fit to retry the view.");
    else if (!point) status("Loading depth profile…");
    else if (xyDraft) status("XY draft · Inspect to apply · Esc to reset");
    else if (draft) status("Render Z "+Z+" shown · Depth edit pending");
    else if (feedback) status(feedback);
    else if (mapBusy) status("Updating map…");
    else status(info.generated?"Invented values · No scan or model":"Render indices · Physical scan position unknown");
  }

  function surface(c) {
    const b = c.getBoundingClientRect(), w = b.width, h = b.height;
    const scale = Math.min(2,window.devicePixelRatio || 1);
    const a = Math.max(1,Math.round(w*scale)), d = Math.max(1,Math.round(h*scale));
    if (a !== c.width || d !== c.height) { c.width=a; c.height=d; }
    const g=c.getContext("2d");
    g.setTransform(a/Math.max(1,w),0,0,d/Math.max(1,h),0,0);
    g.fillStyle=paper; g.fillRect(0,0,w,h);
    g.font='11px "Cascadia Mono",Consolas,monospace';
    g.textBaseline="middle";
    return {g,w,h};
  }
  function line(g,x,y,u,v,color,width=1) {
    g.beginPath(); g.moveTo(x,y); g.lineTo(u,v);
    g.strokeStyle=color; g.lineWidth=width; g.stroke();
  }
  function label(g,text,x,y,align="center",color=tick) {
    g.textAlign=align; g.fillStyle=color; g.fillText(String(text),x,y);
  }
  function dot(g,x,y,r,color) {
    g.beginPath(); g.arc(x,y,r,0,Math.PI*2); g.fillStyle=color; g.fill();
  }
  function stripes(g,x,y,w,h) {
    if (w<=0 || h<=0) return;
    g.save(); g.beginPath(); g.rect(x,y,w,h); g.clip();
    g.fillStyle="#192328"; g.fillRect(x,y,w,h);
    for(let k=-h;k<w;k+=7) line(g,x+k,y+h,x+k+h,y,"#2b3740");
    g.restore();
  }
  function loc(ev,c) {
    const b=c.getBoundingClientRect();
    return [ev.clientX-b.left,ev.clientY-b.top];
  }
  function transform(c,whole=false) {
    const {width:w,height:h}=c.getBoundingClientRect();
    const k=whole ? Math.min(w/W,h/H) : zoom;
    return {k, w,h, left:w/2-k*(whole?W/2:cx), top:h/2-k*(whole?H/2:cy)};
  }
  function nativeXY(ev,c,whole=false) {
    const [u,v]=loc(ev,c), {k,left,top}=transform(c,whole);
    const x=Math.floor((u-left)/k), y=Math.floor((v-top)/k);
    return x>=0&&x<W&&y>=0&&y<H?[x,y]:null;
  }
  function constrain() {
    const b=map.getBoundingClientRect();
    const hw=Math.min(W/2,b.width/(2*zoom)), hh=Math.min(H/2,b.height/(2*zoom));
    cx=clamp(cx,hw,W-hw); cy=clamp(cy,hh,H-hh);
  }
  async function raster(x,y,w,h,ow,oh,signal) {
    const args=new URLSearchParams({x,y,w,h,ow,oh});
    const r=await retrieve("./map?"+args,signal);
    const image=await createImageBitmap(await r.blob());
    if (image.width!==ow||image.height!==oh) { image.close(); throw new Error("size"); }
    return image;
  }
  function drawMap() {
    const {g,w,h}=surface(map),t=transform(map);
    const paint=({img,x,y,width,height})=>{
      g.imageSmoothingEnabled=zoom<1;
      g.drawImage(img,t.left+x*zoom,t.top+y*zoom,width*zoom,height*zoom);
    };
    if(overview)paint({img:overview,x:0,y:0,width:W,height:H});
    if(layer)paint(layer);
    const px=t.left+(X+.5)*zoom, py=t.top+(Y+.5)*zoom;
    g.save(); g.beginPath(); g.rect(t.left,t.top,W*zoom,H*zoom); g.clip();
    line(g,px,0,px,h,"#79dfc141"); line(g,0,py,w,py,"#79dfc141");
    if(zoom>=8){g.strokeStyle=teal;g.lineWidth=1;g.strokeRect(px-zoom/2,py-zoom/2,zoom,zoom);}
    g.restore();
    for (const [a,b] of [[1,0],[-1,0],[0,1],[0,-1]]) {
      for (const [color,width] of [["#080f10",4],[teal,1.6]])
        line(g,px+a*5,py+b*5,px+a*15,py+b*15,color,width);
    }
    if(zoom<8){dot(g,px,py,3.3,paper);dot(g,px,py,1.9,teal);}
    const pane=surface(mini), q=transform(mini,true), ctx=pane.g;
    if(overview)ctx.drawImage(overview,q.left,q.top,W*q.k,H*q.k);
    const a=q.left+Math.max(0,-t.left/zoom)*q.k, b=q.top+Math.max(0,-t.top/zoom)*q.k;
    const vw=Math.min(W,w/zoom)*q.k, vh=Math.min(H,h/zoom)*q.k;
    ctx.fillStyle="#04080a88";ctx.beginPath();ctx.rect(0,0,pane.w,pane.h);
    ctx.rect(a,b,vw,vh);ctx.fill("evenodd");ctx.strokeStyle=teal;ctx.lineWidth=1;ctx.strokeRect(a,b,vw,vh);
    dot(ctx,q.left+(X+.5)*q.k,q.top+(Y+.5)*q.k,2.6,amber);
    el("zoomLabel").textContent=zoom<.01?(zoom*100).toFixed(2)+"%":Math.round(zoom*100)+"%";
    const reduced=zoom<1||!layer||layer.img.width<layer.width||layer.img.height<layer.height;
    el("mapScale").textContent=mapFailed?"View unavailable":
      mapBusy?"Updating view…":(reduced?"Averaged view":"Native pixels");
    const limits=[zoom<=Math.min(1,fit)+1e-8,zoom>=Math.max(fit,32)];
    for(const [i,id] of ["zoomOut","zoomIn"].entries()){
      const button=el(id);
      if(limits[i]&&document.activeElement===button)map.focus({preventScroll:true});
      button.disabled=limits[i];
    }
  }
  function updateMap(delay=0) {
    constrain();
    cancelAnimationFrame(frame); frame=requestAnimationFrame(drawMap);
    clearTimeout(timer); tileRequest?.abort();
    const controller=tileRequest=new AbortController();
    mapBusy=true;ready();
    timer=setTimeout(async()=>{
      const {w,h,left,top}=transform(map);
      const x=clamp(Math.floor(-left/zoom),0,W-1),y=clamp(Math.floor(-top/zoom),0,H-1);
      const tw=clamp(Math.ceil((w-left)/zoom),x+1,W)-x;
      const th=clamp(Math.ceil((h-top)/zoom),y+1,H)-y;
      const ow=Math.min(2048,tw,Math.max(1,Math.ceil(tw*zoom))),oh=Math.min(2048,th,Math.max(1,Math.ceil(th*zoom)));
      try {
        const img=await raster(x,y,tw,th,ow,oh,controller.signal);
        if(controller!==tileRequest){img.close();return;}
        layer?.img.close();layer={x,y,width:tw,height:th,img};
        mapBusy=false;mapFailed=false;drawMap();
      } catch(error) {
        if(controller!==tileRequest)return;
        clearCopy();
        layer?.img.close();layer=null;
        mapBusy=false;mapFailed=true;drawMap();
      }
      ready();
    },delay);
  }


  function drawProfile() {
    const {g,w,h}=surface(chart);
    const left=38,right=w-12,top=17,bottom=h-25,dx=(right-left)/(N-1);
    const px=z=>left+dx*z,py=v=>bottom-(bottom-top)*v/255;
    const start=px(Math.max(0,lo-.5)), end=px(Math.min(N-1,hi-.5));
    stripes(g,left,top,start-left,bottom-top);
    stripes(g,end,top,right-end,bottom-top);
    for(const n of [0,64,128,192,255]){
      line(g,left,py(n),right,py(n),"#263138");
      if(h>130 || n===0 || n===128 || n===255)label(g,n,left-8,py(n),"right");
    }
    const tickStep=[1,2,5,10,20,50,100,200,500,1000].find(n=>n*dx>37) || Math.ceil(50/dx);
    const ticks=[0];
    for(let v=tickStep;v<N-1 && px(v)<right-30;v+=tickStep)ticks.push(v);
    ticks.push(N-1);
    for(const v of ticks){
      line(g,px(v),top,px(v),bottom,"#27333a86");
      label(g,v,px(v),bottom+13,v===0?"left":v===N-1?"right":"center");
    }
    if(!point){
      chart.setAttribute("aria-label",pointFailed?"Depth profile unavailable":"Loading depth profile");
      return;
    }
    const values=point.head3d_u8;
    const path=new Path2D();
    values.forEach((v,i)=>i?path.lineTo(px(i+lo),py(v)):path.moveTo(px(lo),py(v)));
    const fill=new Path2D(path);
    fill.lineTo(px(hi-1),bottom);fill.lineTo(px(lo),bottom);fill.closePath();
    g.fillStyle="#ffb47e20";g.fill(fill);
    g.lineJoin="round";g.lineWidth=2;g.strokeStyle=amber;g.stroke(path);
    if(dx>=5)for(let i=0;i<values.length;i++)dot(g,px(i+lo),py(values[i]),1.9,amber);
    const selected=Z>=lo&&Z<hi, selectedY=py(values[Z-lo]??0);
    g.setLineDash([4,3]);line(g,px(Z),top-2,px(Z),bottom,selected?amber:"#ced5d8",1.25);g.setLineDash([]);
    if(selected){ dot(g,px(Z),selectedY,5.6,paper);dot(g,px(Z),selectedY,3.8,amber); }
    else label(g,"Unscored",clamp(px(Z),left+42,right-44),top+9,"center","#d1dce2");
    chart.setAttribute("aria-label","X "+X+", Y "+Y+", render Z "+Z+". "+
      (selected?"3D byte "+values[Z-lo]+", "+el("storage").textContent:"Unscored")+
      ". Scored from "+lo+" to "+(hi-1)+". Input support unknown.");
  }

  function section(which) {
    const canvas=el(which), {g,w,h}=surface(canvas);
    if(!point)return;
    const data=point[which], col=which==="xz"?X:Y;
    const left=34,right=w-10,top=8,bottom=h-21;
    const cols=data.rows[0].length,dw=right-left,dh=bottom-top;
    const dx=dw/cols,dy=dh/N;
    stripes(g,left,top,dw,dy*lo);stripes(g,left,top+hi*dy,dw,dy*(N-hi));
    // Logical score bytes include zero fill. Storage is labeled for the selection only.
    const stamp=document.createElement("canvas");stamp.width=cols;stamp.height=hi-lo;
    const ctx=stamp.getContext("2d"), b=ctx.createImageData(cols,hi-lo);
    let k=0;
    for(const row of data.rows)for(const v of row){
      b.data[k++]=v;b.data[k++]=v;b.data[k++]=v;b.data[k++]=255;
    }
    ctx.putImageData(b,0,0);g.imageSmoothingEnabled=false;
    g.drawImage(stamp,left,top+lo*dy,dw,(hi-lo)*dy);
    const xx=left+(col-data.start+.5)*dx,yy=top+(Z+.5)*dy;
    line(g,xx,top,xx,bottom,teal,1.15);line(g,left,yy,right,yy,amber,1.15);
    g.strokeStyle=amber; g.strokeRect(xx-3.5,yy-3.5,7,7);
    label(g,data.start,left,bottom+12,"left");label(g,data.start+cols-1,right,bottom+12,"right");
    label(g,0,left-6,top+4,"right");label(g,N-1,left-6,bottom-4,"right");
    if(yy>top+15&&yy<bottom-15)label(g,Z,left-6,yy,"right",amber);
  }

  // Draw only committed values. Resize and point callbacks must not edit the Z field.
  function renderSelection() {
    const scored=Z>=lo&&Z<hi;
    const v=point?.head3d_u8[Z-lo];
    el("z").value=Z;
    el("label3d").textContent="3D byte at render Z "+Z;
    el("value2d").textContent=point?point.head2d_u8:"—";
    el("value3d").textContent=point?(scored?v:"Unscored"):"—";
    el("storage").textContent=!point?(pointFailed?"Unavailable":"Loading…"):
      !scored?"No byte":point.head3d_storage[Z-lo]==="fill"?"Absent tile · fill":
      v===0?"Stored zero":"Stored byte";
    drawProfile();section("xz");section("yz");
    ready();
  }
  function depth(z) {
    Z=clamp(Math.round(z),0,N-1);
    zBox.value=Z;
    renderSelection();
  }

  async function select(x,y,center=false) {
    X=clamp(x,0,W-1);Y=clamp(y,0,H-1);
    el("x").value=X;el("y").value=Y;
    el("selected").textContent="X "+X+"  Y "+Y;
    el("xzAt").textContent="at Y "+Y;
    el("yzAt").textContent="at X "+X;
    el("cursor").textContent=regions?regions.cursor(X,Y):"X "+X+"   Y "+Y;
    clearCopy();
    point=null;pointFailed=false;
    const {left,top,w,h}=transform(map);
    const u=left+(X+.5)*zoom,v=top+(Y+.5)*zoom;
    if(center||u<0||v<0||u>=w||v>=h){
      cx=X+.5;cy=Y+.5;updateMap();
    }else drawMap();
    renderSelection();
    probeRequest?.abort();
    const controller=probeRequest=new AbortController();
    try {
      const r=await retrieve("./point?"+new URLSearchParams({x:X,y:Y}),controller.signal);
      const data=await r.json();
      if(controller!==probeRequest)return;
      const bytes=data.head3d_u8, storage=data.head3d_storage;
      if(data.x!==X||data.y!==Y||!Array.isArray(bytes)||bytes.length!==hi-lo||
         !Array.isArray(storage)||storage.length!==hi-lo||data.column_support!=="unknown"||
         bytes.some((v,i)=>!Number.isInteger(v)||v<0||v>255||
           !(storage[i]==="stored"||(storage[i]==="fill"&&v===0))))
        throw new Error("Unexpected point or storage");
      point=data;
      renderSelection();
    } catch(error) {
      if(controller!==probeRequest)return;
      point=null;pointFailed=true;renderSelection();
    }
  }

  function zoomAt(factor,u,v) {
    const t=transform(map),next=clamp(factor,Math.min(1,fit),Math.max(fit,32));
    const ax=u??t.w/2,ay=v??t.h/2;
    cx+=(ax-t.w/2)*(1/zoom-1/next);
    cy+=(ay-t.h/2)*(1/zoom-1/next);
    zoom=next;atFit=Math.abs(zoom-fit)<1e-8;updateMap(40);
  }
  function fitMap() {
    cx=W/2;cy=H/2;zoom=fit;atFit=true;updateMap();
  }
  function nativeView() {
    cx=X+.5;cy=Y+.5;zoom=1;atFit=false;updateMap();
  }
  function resize() {
    const {width,height}=map.getBoundingClientRect();
    fit=Math.min(width/W,height/H);
    if(!fit)return;
    if(!zoom||atFit)fitMap();
    else{zoom=Math.max(zoom,Math.min(1,fit));updateMap(60);}
    renderSelection();
  }

  const k=Math.min(1,800/W,600/H);
  async function openOverview(){
    overview=await raster(0,0,W,H,Math.max(1,Math.ceil(W*k)),Math.max(1,Math.ceil(H*k)));
  }
  // Do not attach live inspection controls to a failed region bootstrap.
  if(regions){
    await openOverview();
    regions.bind((x,y)=>select(x,y,true),()=>{clearCopy();ready();});
    document.querySelector("main").inert=false;
  }
  el("coords").addEventListener("submit",e=>{
    e.preventDefault();
    const a=el("x").valueAsNumber,b=el("y").valueAsNumber;
    if(Number.isInteger(a)&&a>=0&&a<W&&Number.isInteger(b)&&b>=0&&b<H) {
      const viaField=document.activeElement.matches("#x,#y");
      select(a,b,true);
      if(viaField)map.focus();
    }
  });
  el("coords").addEventListener("keydown",e=>{
    if(e.key!=="Escape")return;
    e.preventDefault();
    el("x").value=X;el("y").value=Y;ready();
    map.focus();
  });
  el("copy").onclick=async()=>{
    if(!point||el("copy").disabled)return;
    clearCopy();
    const token=copyId, {x,y}=point;
    const focus=document.activeElement, scroll=window.scrollY;
    const text=JSON.stringify([{x,y}]);
    let manual=false;
    try {await navigator.clipboard.writeText(text);}
    catch {manual=true;}
    if(token!==copyId||el("copy").disabled)return;
    feedback=manual?"Copy manually · "+text:"Copied X "+x+"  Y "+y+" for profiles.py";
    ready();
    // A late success should not pull someone back after they move on.
    if(manual||(document.activeElement===focus&&window.scrollY===scroll))
      el("status").scrollIntoView({block:"nearest"});
    if(!manual)notice=setTimeout(()=>{feedback="";ready();},2400);
  };
  el("z").oninput=e=>depth(e.target.valueAsNumber);
  function commitDepth() {
    if(!validZ()){ready();return false;}
    depth(zBox.valueAsNumber);
    return true;
  }
  zBox.onchange=commitDepth;
  zBox.onkeydown=e=>{
    if(e.key==="Escape"){
      e.preventDefault();depth(Z);chart.focus();
    }else if(e.key==="Enter"){
      e.preventDefault();
      if(commitDepth())chart.focus();
    }
  };
  el("zoomIn").onclick=()=>zoomAt(zoom*2);
  el("zoomOut").onclick=()=>zoomAt(zoom/2);
  el("fit").onclick=fitMap;
  el("native").onclick=nativeView;
  map.addEventListener("wheel",e=>{
    if(e.ctrlKey||e.metaKey)return;
    e.preventDefault();
    zoomAt(zoom*(e.deltaY<0?1.35:1/1.35),...loc(e,map));
  },{passive:false});

  let drag=null;
  map.onpointerdown=e=>{
    if(e.button!==0||drag)return;
    map.focus({preventScroll:true});map.setPointerCapture(e.pointerId);
    drag={pointer:e.pointerId,x:e.clientX,y:e.clientY,cx,cy,moved:false};
  };
  map.onpointermove=e=>{
    if(drag&&drag.pointer===e.pointerId){
      const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
      if(Math.abs(dx)+Math.abs(dy)>3)drag.moved=true;
      if(drag.moved){
        cx=drag.cx-dx/zoom;cy=drag.cy-dy/zoom;updateMap(100);
      }
    }
    const pos=nativeXY(e,map);
    el("cursor").textContent=regions?(pos?regions.cursor(...pos):regions.cursor(X,Y)):
      pos?"Pointer X "+pos[0]+"   Y "+pos[1]:"X "+X+"   Y "+Y;
  };
  map.onpointerleave=()=>{el("cursor").textContent=regions?regions.cursor(X,Y):"X "+X+"   Y "+Y;};
  map.onpointerup=e=>{
    if(!drag||drag.pointer!==e.pointerId)return;
    const pos=nativeXY(e,map),moved=drag.moved;
    drag=null;
    if(!moved&&pos&&!mapFailed)select(...pos);
    if(moved)updateMap();
  };
  map.onpointercancel=map.onlostpointercapture=()=>{drag=null;};
  mini.onclick=e=>{
    const pos=nativeXY(e,mini,true);
    if(pos)select(...pos,true);
  };
  function scrub(e) {
    const [px]=loc(e,chart);
    depth((px-38)/(chart.getBoundingClientRect().width-50)*(N-1));
  }
  chart.onpointerdown=e=>{
    if(e.button===0){chart.setPointerCapture(e.pointerId);scrub(e);}
  };
  chart.onpointermove=e=>{if(chart.hasPointerCapture(e.pointerId))scrub(e);};
  for(const name of ["xz","yz"]) {
    const c=el(name);
    c.onclick=e=>{
      if(!point)return;
      const [u,v]=loc(e,c),{width,height}=c.getBoundingClientRect();
      if(u<34||u>=width-10||v<8||v>=height-21)return;
      const axis=point[name],index=axis.start+Math.floor((u-34)*axis.rows[0].length/(width-44));
      depth(Math.floor((v-8)*N/(height-29)));
      select(name==="xz"?index:X,name==="yz"?index:Y);
    };
  }
  document.addEventListener("keydown",e=>{
    if(regions && e.target.closest("#regions"))return;
    if(e.ctrlKey||e.metaKey||e.altKey||e.target.matches("input,textarea,select"))return;
    const move={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if(move){e.preventDefault();select(X+move[0],Y+move[1]);}
    else if(e.key==="["||e.key==="]"){e.preventDefault();depth(Z+(e.key==="["?-1:1));}
    else if(e.key.toLowerCase()==="f")fitMap();
    else if(e.key==="1")nativeView();
  });
  if(!regions)await openOverview();
  resize();
  select(X,Y);
  const watcher=new ResizeObserver(()=>resize());
  for(const canvas of [map,mini,chart,el("xz"),el("yz")])watcher.observe(canvas);
})().catch(()=>{
  document.body.dataset.ready="no";
  const note=document.getElementById("regionNote");
  if(note&&!document.getElementById("regions").hidden)
    note.textContent="This region could not open. Check the export or select a different region.";
  document.getElementById("profile").setAttribute("aria-label","Depth profile unavailable");
  document.getElementById("copy").disabled=true;
  document.getElementById("storage").textContent="Unavailable";
  document.getElementById("mapScale").textContent="View unavailable";
  document.getElementById("status").textContent="Unable to read this pair. Check the local server and bundle.";
});
