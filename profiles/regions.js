/* Optional local navigator. One document and one immutable URL per region.
   A fragment carries only the parent pixel and native Z across the handoff. */
"use strict";
function regionNavigator(index) {
  const el=id=>document.getElementById(id);
  const {regions:rows,active,parent_shape_zyx:[n,height,width]}=index;
  const row=rows[active], [x0,y0,x1,y1]=row.box_xyxy;
  const contains=(r,x,y)=>{
    const [l,t,bx,by]=r.box_xyxy;
    return l<=x&&x<bx&&t<=y&&y<by;
  };
  const center=r=>{
    const [l,t,bx,by]=r.box_xyxy;
    return [Math.floor((l+bx)/2),Math.floor((t+by)/2)];
  };
  const caption=r=>{
    const [l,t,bx,by]=r.box_xyxy;
    return r.bundle+" · X ["+l+", "+bx+") · Y ["+t+", "+by+")";
  };
  const pick=el("regionPick"), search=el("regionSearch"), open=el("regionOpen");
  const px=el("parentX"), py=el("parentY"), matches=el("regionMatches");
  const say=text=>{el("regionNote").textContent=text;};
  let [u,v]=center(row), z=Math.floor(n/2), reader=null, refresh=null, draft=false, leaving=false;
  const supplied=location.hash.slice(1);
  if(supplied){
    history.replaceState(null,"",location.pathname);
    if(!/^(?:0|[1-9][0-9]{0,9})(?:,(?:0|[1-9][0-9]{0,9})){2}$/.test(supplied))
      throw new Error("Invalid parent cursor");
    const [x,y,depth]=supplied.split(",").map(Number);
    if(!contains(row,x,y)||depth>=n)throw new Error("Outside the selected region");
    u=x;v=y;z=depth;
  }
  document.title=row.bundle+" · Depth Desk";
  el("regions").hidden=false;
  el("regionBox").textContent=caption(row);
  el("regionLegend").textContent="Parent "+width+" × "+height+" · zero-based XY · Z is native";
  el("coords").setAttribute("aria-label","Inspect a pixel within this region");
  el("copy").textContent="Copy local XY";
  el("copy").title="For profiles.py on "+row.bundle+" only";
  px.max=width-1;py.max=height-1;
  px.value=u;py.value=v;

  const parentDraft=()=>px.valueAsNumber!==u||py.valueAsNumber!==v;
  function refreshFields(){
    refresh?.();
    if(parentDraft())say("Parent draft · Go to inspect or Esc to reset. Local selection unchanged.");
    else say("");
  }
  px.oninput=py.oninput=refreshFields;
  el("parentCoords").onkeydown=e=>{
    if(e.key==="Escape"){
      e.preventDefault();
      px.value=u;py.value=v;refreshFields();
    }
  };

  function showChoice(){
    if(pick.value===""){say("No matching region.");return;}
    const next=rows[Number(pick.value)];
    say(caption(next)+(contains(next,u,v)?" · Keeps this parent pixel.":" · Opens at its center."));
  }
  function filter(){
    const word=search.value.trim().toLowerCase();
    pick.replaceChildren();
    rows.forEach((r,i)=>{
      if(!r.bundle.includes(word))return;
      const option=new Option(r.bundle,String(i),false,i===active);
      option.title=caption(r);
      pick.add(option);
    });
    pick.disabled=open.disabled=!pick.length;
    if(!open.disabled&&pick.selectedIndex<0)pick.selectedIndex=0;
  }
  filter();
  search.oninput=()=>{filter();showChoice();};
  pick.onchange=showChoice;
  function navigate(i,x,y,applyingParent=false){
    if(leaving)return;
    if(draft){say("Apply the local XY or Z draft first, or press Esc in that field.");return;}
    if(!applyingParent&&parentDraft()){
      say("Parent draft · Press Enter or Go to inspect, or Esc to reset before switching.");
      (px.valueAsNumber!==u?px:py).focus();
      return;
    }
    if(!contains(rows[i],x,y))return;
    if(i===active&&reader){
      px.value=x;py.value=y;say("");
      reader(x-x0,y-y0);
      return;
    }
    // The name is strictly region-NNNN. Do not transmit coordinates in the URL path.
    const next=new URL("../"+rows[i].bundle+"/",location.href);
    next.hash=[x,y,z].join(",");
    leaving=true;
    el("copy").disabled=true;
    document.querySelector("main").inert=true;
    say("Opening "+rows[i].bundle+"…");
    if(i===active){
      // A same-path fragment change alone does not reload a failed viewer.
      history.replaceState(null,"",next);
      location.reload();
    }else location.replace(next);
  }
  open.onclick=()=>{
    if(pick.value==="")return;
    const i=Number(pick.value);
    const [x,y]=contains(rows[i],u,v)?[u,v]:center(rows[i]);
    navigate(i,x,y);
  };
  el("parentCoords").onsubmit=e=>{
    e.preventDefault();
    const x=px.valueAsNumber,y=py.valueAsNumber;
    if(!Number.isInteger(x)||!Number.isInteger(y))return;
    const i=contains(row,x,y)?active:rows.findIndex(r=>contains(r,x,y));
    if(i<0){
      px.value=u;py.value=v;refresh?.();
      say("No region covers parent X "+x+", Y "+y+". Selection unchanged.");
      return;
    }
    navigate(i,x,y,true);
  };
  let previous="";
  function update(x,y,depth,dirty,valid){
    const moved=u!==x+x0||v!==y+y0;
    u=x+x0;v=y+y0;z=depth;draft=dirty;
    if(moved){px.value=u;py.value=v;}
    const description="Parent "+u+", "+v+" · Local "+x+", "+y+" · Z "+z;
    el("regionPixel").textContent=valid?description:"Requested · "+description;
    const key=u+","+v;
    if(key===previous)return;
    previous=key;
    matches.replaceChildren();
    rows.forEach((r,i)=>{
      if(!contains(r,u,v))return;
      const b=document.createElement("button");
      b.type="button";b.textContent=r.bundle.slice(7);
      b.title=caption(r);b.setAttribute("aria-label",r.bundle+" at parent "+u+", "+v);
      if(i===active)b.setAttribute("aria-current","true");
      b.onclick=()=>navigate(i,u,v);
      matches.append(b);
    });
    el("regionCount").textContent=matches.children.length;
    say(matches.children.length>1?"Overlapping outputs can differ. Select a region to inspect its own bytes.":"");
  }
  // Keep the intended address visible even if the selected map is unavailable.
  update(u-x0,v-y0,z,false,false);
  return {
    copyBlocked:()=>leaving||parentDraft(),
    name:row.bundle, start:[u-x0,v-y0,z],
    verify(info){
      if(info.shape_zyx.join(",")!==[n,y1-y0,x1-x0].join(",") ||
          info.evaluated_z_interval.join(",")!==index.evaluated_z_interval.join(",") ||
          info.reverse_z!==index.reverse_z||info.sampling_um!==index.sampling_um)
        throw new Error("Inconsistent region");
    },
    cursor:(x,y)=>"Parent "+(x+x0)+", "+(y+y0)+" · Local "+x+", "+y,
    bind:(select,sync)=>{reader=select;refresh=sync;},
    update
  };
}
