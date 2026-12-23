import {useEffect, useRef, useState} from "react";
import {Camera, Download, Search, Video} from "lucide-react";
import "./automatic.css";

type Headers = {"X-Admin-Key":string};
type Comparison = {score:number;limited?:boolean;track_supported?:boolean;qualifies?:boolean;aligned?:boolean;size?:number;box?:number[]}
type Frame = Comparison & {comparisons?:Comparison[];extra?:boolean;frame:number;seconds:number;score:number;group:number};
type Job = {embedding?:string;fully_checked?:boolean;fpm:number;adaptive?:boolean;ambiguous?:number;model?:string;device?:string;sha256?:string;detected?:number;limited?:number;rejected?:number;
  max_score?:number;extra_samples?:number;pass_number?:number;reference_quality?:Comparison;quick?:boolean;runtime?:number;setup_seconds?:number;chunks?:number;qualified?:number;usable?:number;top_k?:number;review_only?:boolean;id:string;filename:string;status:string;stage?:string;error?:string;outcome?:string;
  threshold:number;samples:number;seconds?:number;duration?:number;groups?:number;frames?:Frame[]};

function stamp(seconds:number){
  const ms = Math.round(seconds*1000);
  return [Math.floor(ms/3600000),Math.floor(ms/60000)%60,Math.floor(ms/1000)%60]
    .map(n=>String(n).padStart(2,"0")).join(":")+"."+String(ms%1000).padStart(3,"0");
}

function Evidence({url,headers,name,alt}:{url:string;headers:Headers;name:string;alt:string}){
  const [image,setImage]=useState("");
  const [failed,setFailed]=useState(false);
  useEffect(()=>{
    let object="",live=true;
    const controller=new AbortController();
    setImage("");setFailed(false);
    fetch(url+"/"+name,{headers,signal:controller.signal}).then(r=>{
      if(!r.ok) throw Error();
      return r.blob();
    }).then(blob=>{if(live){object=URL.createObjectURL(blob);setImage(object)}})
      .catch(()=>{if(live)setFailed(true)});
    return ()=>{live=false;controller.abort();if(object)URL.revokeObjectURL(object)};
  },[url,headers,name]);
  if(failed)return <span role="alert">Image unavailable</span>;
  if(!image)return <span>Loading…</span>;
  return <div><a aria-label={"View "+alt} href={image} target="_blank" rel="noreferrer"><img src={image} alt={alt}/></a>
    <a className="auto-link" download={name} href={image}><Download size={14}/>{alt}</a></div>
}

function LocalPreview({file}:{file:File}){
  const ref=useRef<HTMLVideoElement>(null);
  const [ready,setReady]=useState(false);
  const [error,setError]=useState("");
  useEffect(()=>{
    const player=ref.current!;
    const url=URL.createObjectURL(file);
    setReady(false);setError("");player.src=url;
    return ()=>{player.pause();player.removeAttribute("src");URL.revokeObjectURL(url)};
  },[file]);
  function save(){
    const player=ref.current;
    if(!player||player.readyState<2||player.seeking)return;
    player.pause();
    const canvas=document.createElement("canvas");
    canvas.width=player.videoWidth;canvas.height=player.videoHeight;
    const ctx=canvas.getContext("2d");
    if(!ctx){setError("Frame capture unavailable.");return}
    ctx.drawImage(player,0,0);
    const name="unverified-"+stamp(player.currentTime).replace(/:/g,"-")+".png";
    canvas.toBlob(blob=>{
      if(!blob){setError("Could not save this frame.");return}
      const link=document.createElement("a");
      link.href=URL.createObjectURL(blob);link.download=name;link.click();
      window.setTimeout(()=>URL.revokeObjectURL(link.href),30000);
    });
  }
  return <section className="panel">
    <h2>Local video preview</h2>
    <p>This preview stays local. Starting a search uploads both files. Pause or seek to inspect a frame.</p>
    <video controls preload="auto" ref={ref} style={{width:"100%",maxHeight:360}}
      onLoadedData={()=>setReady(true)} onSeeking={()=>setReady(false)} onSeeked={()=>setReady(true)}
      onError={()=>{setReady(false);setError("Browser preview unavailable. Try a browser-compatible MP4 or WebM.")}}/>
    {error&&<p role="alert">{error}</p>}
    <button className="secondary" disabled={!ready} onClick={save}>Download unverified frame</button>
  </section>
}

export default function AutomaticDetection({api,headers}:{api:string;headers:Headers}){
  const endpoint=api+"/api/automatic";
  const [photo,setPhoto]=useState<File>();
  const [video,setVideo]=useState<File>();
  const [preview,setPreview]=useState("");
  const [fpm,setFpm]=useState(2);
  const [recall,setRecall]=useState<number>();
  const [pilot,setPilot]=useState<{engine?:string;review_only?:boolean;genuine_accept_rate:number;false_accept_rate:number}>();
  const [agreed,setAgreed]=useState(false);
  const [threshold,setThreshold]=useState<number>();
  const [attempt,retry]=useState(0);
  const [problem,setProblem]=useState("");
  const [job,setJob]=useState<Job>();
  const [sending,setSending]=useState(false);
  const [quick,setQuick]=useState(true);
  const [adaptive,setAdaptive]=useState(false);
  const [exhaustive,setExhaustive]=useState(false);
  const [limit,setLimit]=useState(5);
  const [page,setPage]=useState(0);
  const [confirmed,confirmFrame]=useState<number>();
  const [poll,recheck]=useState(0);
  const active=job?.status==="processing"||job?.status==="queued";
  useEffect(()=>{
    const url=photo?URL.createObjectURL(photo):"";
    setPreview(url);return ()=>{if(url)URL.revokeObjectURL(url)};
  },[photo]);
  useEffect(()=>{
    let live=true;
    setProblem("");setThreshold(undefined);setPilot(undefined);setAgreed(false);
    fetch(endpoint+"/availability",{headers}).then(async r=>{
      const result=await r.json();
      if(!r.ok)throw Error(result.detail||"Check backend configuration.");
      if(live){setThreshold(result.threshold);setRecall(result.recall);setPilot(result.review_only?result.pilot:undefined)}
    }).catch(e=>{if(live)setProblem(e.message)});
    return ()=>{live=false};
  },[attempt,headers,endpoint]);
  useEffect(()=>{
    if(!active||!job)return;
    let live=true,timer=0;
    async function check(){
      try{
        const response=await fetch(endpoint+"/"+job?.id,{headers});
        if(!response.ok)throw Error();
        const next:Job=await response.json();
        if(!live)return;
        setJob(next);setProblem("");
        if(["processing","queued"].includes(next.status))timer=window.setTimeout(check,job?.samples?850:400);
      }catch{if(live)setProblem("Cannot reach the job. Check your server and retry status.")}
    }
    check();return ()=>{live=false;window.clearTimeout(timer)};
  },[active,job?.id,poll,endpoint,headers]);
  async function downloadLog(){
    try{
      const response=await fetch(endpoint+"/"+job?.id+"/samples.jsonl",{headers});
      if(!response.ok)throw Error();
      const a=document.createElement("a");
      a.href=URL.createObjectURL(await response.blob());
      a.download="samples.jsonl";
      a.click();
      window.setTimeout(()=>URL.revokeObjectURL(a.href),30000);
    }catch{setProblem("Unable to download the scan log.")}
  }
  async function start(){
    if(!photo||!video||!threshold||(pilot&&!agreed)||active||sending)return;
    const body=new FormData();body.append("query_image",photo);body.append("video",video);
    setSending(true);setProblem("");setJob(undefined);setPage(0);confirmFrame(undefined);
    try{
      const r=await fetch(endpoint+"?fpm="+fpm+"&top_k="+limit+"&adaptive="+adaptive+"&exhaustive="+(adaptive&&exhaustive)+(pilot?"&review_only=true&quick="+quick:""),{method:"POST",headers,body});
      const result=await r.json();
      if(!r.ok)throw Error(typeof result.detail==="string"?result.detail:"Check both files and retry.");
      setJob(result);
    }catch(e){setProblem(e instanceof Error?e.message:"Upload failed.")}
    finally{setSending(false)}
  }
  const frames=job?(job.frames||[]).filter(f=>f.qualifies&&f.score>=job.threshold&&
    (!f.limited||(job.review_only&&job.model==="sface-2021dec.onnx"&&f.aligned&&f.track_supported))):[];
  const url=endpoint+"/"+job?.id;
  const percent=job?.duration?Math.min(99,Math.floor(100*(job.seconds||0)/job.duration)):undefined;
  return <div className="auto-detect">
    <section className="panel">
      <div className="auto-inputs">
        <label>{preview?<img className="auto-photo" alt="Reference preview" src={preview}/>:<Camera/>}
          <b>Query image</b><small>{photo?.name||"Select a JPG, PNG or WebP with one clear face"}</small>
          <input type="file" aria-label="Query image" disabled={active||sending} accept=".jpg,.jpeg,.png,.webp" onChange={e=>{setJob(undefined);setPhoto(e.target.files?.[0])}}/></label>
        <label><Video/><b>CCTV video</b><small>{video?.name||"Select MP4, MOV, AVI, MKV or WebM"}</small>
          <input type="file" aria-label="CCTV video" disabled={active||sending} accept=".mp4,.mov,.avi,.mkv,.webm" onChange={e=>{setJob(undefined);setVideo(e.target.files?.[0])}}/></label>
      </div>
      {pilot&&<div>
        <h3>Unverified candidate review</h3>
        {pilot.engine==="sface"?<p>SFace checks nearby frames for repeated evidence. A candidate needs independent review. Brief appearances can be missed.</p>:
        <p>No validated CCTV identification threshold. At similarity {threshold?.toFixed(4)}, the {pilot.review_only?"held-out pair check":"pilot"} accepted {(pilot.genuine_accept_rate*100).toFixed(2)}% of same-person pairs and {(pilot.false_accept_rate*100).toFixed(3)}% of different-person pairs. Missed detections and unrelated faces are possible.</p>}
        <label><input type="checkbox" checked={agreed} disabled={!!active||sending} onChange={e=>setAgreed(e.target.checked)}/> I understand these frames cannot establish identity or absence.</label>
      </div>}
      <details className="auto-report"><summary>Scan options</summary>
      <div className="auto-options">
        {pilot&&<label><input type="checkbox" checked={quick} disabled={!!active||sending} onChange={e=>setQuick(e.target.checked)}/> Fast scan · YuNet
          <small>Turn off to use RetinaFace.</small></label>}
        <label><input type="checkbox" checked={adaptive} disabled={!!active||sending} onChange={e=>setAdaptive(e.target.checked)}/> Adaptive scan
          <small>Retry if no frame qualifies. {exhaustive?"Check every skipped frame.":"Check up to "+(fpm*4)+" frames/min total."}</small></label>
        {adaptive&&<label><input type="checkbox" checked={exhaustive} disabled={!!active||sending} onChange={e=>setExhaustive(e.target.checked)}/> Every frame on retry
          <small>For short clips. Slower and may surface more false alarms.</small></label>}
      </div>
      </details>
      <div className="auto-row"><label>Frames per minute <select disabled={active||sending} value={fpm} onChange={e=>setFpm(Number(e.target.value))}>{[1,2,5,10,15,30,60,120].map(n=><option key={n}>{n}</option>)}</select></label>
        <label>Top frames <input style={{width:76,padding:8}} type="number" min="1" max="100" value={limit||""} disabled={active||sending} onChange={e=>setLimit(Number(e.target.value))}/></label>
        <button className="primary" disabled={!Number.isInteger(limit)||limit<1||limit>100||!photo||!video||active||sending||!threshold||Boolean(pilot&&!agreed)} onClick={start}><Search size={16}/>{sending?"Uploading…":pilot?"Search for candidates":"Start Search"}</button></div>
      {fpm<=2&&<p>Brief appearances can fall between samples. Increase the rate for short clips.</p>}
      {problem&&<div className="auto-row"><span role="alert" className="error">{problem}</span>
        <button className="secondary" onClick={()=>active?recheck(poll+1):retry(attempt+1)}>{active?"Retry status":"Check configuration"}</button></div>}
      {threshold && recall!==undefined && <p role="status">The model detected {(recall*100).toFixed(2)}% of same-person comparisons in the offline check. CCTV results may differ. Use Manual Review to check for missed appearances.</p>}
      <p>{threshold?"Cosine cutoff "+threshold.toFixed(5)+" · Review candidates manually. A score does not establish identity.":"Search is disabled until calibration passes. Select a CCTV video to preview it locally."}</p>
    </section>
    {video&&(!threshold||pilot)&&!active&&!job&&<LocalPreview file={video}/>}
    {active&&job&&<section className="panel" role="status"><b>{job.stage||"Queued"}</b>
      <progress max="100" value={percent}/>Pass {job.pass_number||1} · {job.runtime??0}s · {job.chunks||0} chunks · {job.samples} frames sampled {percent!==undefined&&" · "+percent+"% of timeline"}</section>}
    {job?.status==="failed"&&<section className="panel" role="alert"><h2>Processing error</h2><p>{job.error}</p></section>}
    {job&&(job.status==="completed"||(active&&frames.length>0))&&<section className="panel">
      <div className="auto-summary"><Evidence url={url} headers={headers} name="query.jpg" alt="Reference"/>
      <div><h2>{active?"Provisional results · Search in progress":job.outcome==="review"?
        job.review_only?"Unverified candidate frames":confirmed?"PERSON FOUND · Reviewer confirmed":"Potential match · Review required":
        job.outcome==="no_faces"?"Inconclusive · No usable faces":
        job.outcome==="ambiguous"?"Inconclusive · Multiple possible faces":
        job.outcome==="not_found"&&job.fully_checked?"PERSON NOT FOUND · All frames checked":
        job.outcome==="not_found"&&!job.review_only?"PERSON NOT FOUND · Sampled frames only":"No Reliable Match Found"}</h2>
      {job.outcome==="ambiguous"&&<p>More than one face passed the cutoff in the same frame. Check the recording manually.</p>}
      {!active&&!frames.length&&<p>The search cannot rule out a missed appearance. Try a denser scan or Manual Review.</p>}
      {job.outcome==="no_faces"&&<p>No face met the minimum image checks. Try a clearer recording.</p>}
      <p>{job.filename} · {job.samples} sampled frames ({job.extra_samples||0} adaptive) · {job.usable||0} face comparisons</p>
      {frames.length>0&&<p>Showing {frames.length} of {job.qualified} qualifying frames · {job.groups} displayed time groups</p>}
      <details className="auto-report"><summary>Processing details</summary>
        <p>Highest cosine including limited faces {job.max_score==null?"unavailable":job.max_score.toFixed(4)} · Cutoff {job.threshold.toFixed(4)}. A cosine score is not a probability.</p>
        <p>{job.ambiguous||0} frames excluded because several faces passed the cutoff.</p>
        <p>{job.quick?"YuNet fast scan":"RetinaFace"} · {job.runtime}s on server (setup {job.setup_seconds}s)</p>
        <p>{job.detected} boxes · {job.rejected} rejected · {job.limited} limited comparisons · {job.chunks} chunks</p>
        <p>{job.model} · {job.embedding} · {job.device}</p>
        {job.reference_quality?.size&&<p>Reference face · {job.reference_quality.size}px short edge · {job.reference_quality.aligned?"five-point aligned":"fallback crop"}</p>}
        <p>Checkpoint SHA-256 <code>{job.sha256}</code></p>
        {!active&&<button className="secondary" onClick={downloadLog}>Download scan log</button>}
      </details>
      {confirmed&&<button className="secondary" onClick={()=>confirmFrame(undefined)}>Undo confirmation for frame {confirmed}</button>}</div></div>
      <div className="auto-gallery">{frames.slice(page*12,page*12+12).map(f=><article key={f.frame}>
        <small className="auto-badge">{confirmed===f.frame?"Reviewer confirmed":f.limited?"Unverified candidate · Small face":"Unverified candidate"}</small>
        <div className="auto-images"><Evidence url={url} name={"frame-"+f.frame+".png"} headers={headers} alt="Full frame"/>
        <Evidence url={url} name={"crop-"+f.frame+".jpg"} headers={headers} alt="Face crop"/></div>
        <b>{stamp(f.seconds)} · {(job.fpm<=2&&!job.adaptive)||(job.model==="sface-2021dec.onnx"&&!job.fully_checked)?"Sample":"Frame"} {f.frame}</b><p>Group {f.group} · Cosine similarity {f.score.toFixed(4)}</p>
        <details className="auto-report"><summary>{f.comparisons?.length||1} face comparison(s) · {f.extra?"Adaptive":"Initial"} pass</summary>
          {f.comparisons?.map((c,i)=><p key={i}>Face {i+1} · {c.score.toFixed(4)} · {c.size}px short edge · {c.aligned?"aligned":"fallback crop"} {c.box&&" · box "+c.box.join(", ")}</p>)}
        </details>
        {!active&&!job.review_only&&f.qualifies&&!f.limited&&<button className="secondary" disabled={!!confirmed} onClick={()=>{if(window.confirm("Confirm this sighting based on independent human review? This decision lasts only for this session."))confirmFrame(f.frame)}}>{confirmed===f.frame?"Confirmed":"Confirm sighting"}</button>}
      </article>)}</div>
      {frames.length>12&&<div className="auto-row"><button className="secondary" disabled={!page} onClick={()=>setPage(page-1)}>Previous</button>
        {page+1} / {Math.ceil(frames.length/12)}<button className="secondary" disabled={(page+1)*12>=frames.length} onClick={()=>setPage(page+1)}>Next</button></div>}
    </section>}
  </div>
}
