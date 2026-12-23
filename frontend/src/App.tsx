import AutomaticDetection from "./AutomaticDetection";
import ManualReview from "./ManualReview";
import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowUpRight, Camera, CheckCircle2, Clock3, FileSearch, Fingerprint, LockKeyhole, LogOut, Play, Plus, Search, ShieldCheck, UploadCloud, Video } from "lucide-react";

type SearchAvailability = { configured: boolean; message: string };
type Candidate = { frame_url?:string; rank:number; frame:number; timestamp:string; similarity:number; crop_url:string|null };
type Job = { outcome?:string; job_id:string; status:string; candidates:Candidate[]; error?:string; output_summary?:string; annotated_video_url?:string|null; annotated_video_urls?:string[]; note?:string; total_chunks?:number; completed_chunks?:number; current_chunk?:number; chunks?:{index:number;status:string}[] };
const API = import.meta.env.VITE_API_URL || "http://localhost:8000";
const stamp = (s:string) => s ? s : "—";

export default function App() {
  const [key,setKey]=useState("");
  const [authed,setAuthed]=useState(false);
  useEffect(()=>{sessionStorage.removeItem("trace_admin_key")},[]);
  const [loginError,setLoginError]=useState("");
  const [query,setQuery]=useState<File|null>(null);
  const [video,setVideo]=useState<File|null>(null);
  const [topK,setTopK]=useState(5);
  const [interval,setIntervalValue]=useState(30);
  const [jobId,setJobId]=useState("");
  const [job,setJob]=useState<Job|null>(null);
  const [busy,setBusy]=useState(false);
  const [dragging,setDragging]=useState(false);
  const [error,setError]=useState("");
  const [openedAuto,setOpenedAuto]=useState(false);
  const [tab,setTab]=useState<"manual"|"automatic"|"search"|"results">("manual");
  const [availability,setAvailability]=useState<SearchAvailability|null>(null);
  const [availabilityError,setAvailabilityError]=useState("");
  const [availabilityAttempt,setAvailabilityAttempt]=useState(0);
  function openSearch(){
    setAvailability(null);setAvailabilityError("");setError("");setTab("search");
    setAvailabilityAttempt(attempt=>attempt+1);
  }
  const headers=useMemo(()=>({"X-Admin-Key":key}),[key]);
  const queryPreview=useMemo(()=>query?URL.createObjectURL(query):"",[query]);
  useEffect(()=>()=>{if(queryPreview)URL.revokeObjectURL(queryPreview)},[queryPreview]);
  function acceptQuery(file?:File){if(file&&["image/jpeg","image/png"].includes(file.type))setQuery(file);else if(file)setError("Choose a JPG or PNG image.");}

  async function readSearchAvailability(signal?:AbortSignal):Promise<SearchAvailability>{
    const response=await fetch(API+"/api/search/availability",{headers,signal});
    if(!response.ok)throw new Error("Cannot check experimental search. Restart the updated backend and retry.");
    const result=await response.json();
    if(typeof result.configured!=="boolean"||typeof result.message!=="string")throw new Error("Invalid search availability response.");
    return result;
  }
  useEffect(()=>{
    if(!authed||tab!=="search")return;
    const controller=new AbortController();
    setAvailability(null);setAvailabilityError("");
    readSearchAvailability(controller.signal)
      .then(result=>{if(!controller.signal.aborted)setAvailability(result)})
      .catch(()=>{if(!controller.signal.aborted)setAvailabilityError("Unable to check experimental search configuration. Restart the updated backend and try again.")});
    return ()=>controller.abort();
  },[authed,tab,headers,availabilityAttempt]);

  async function login(e:React.FormEvent) {
    e.preventDefault(); setLoginError("");
    try { const r=await fetch(API+"/api/auth/verify",{method:"POST",headers,credentials:"include"}); if(!r.ok) throw new Error((await r.json()).detail||"Access denied"); setAuthed(true); }
    catch(err){setLoginError(err instanceof Error?err.message:"Could not connect to API");}
  }
  function logout(){
    void fetch(API+"/api/auth/logout",{method:"POST",headers,credentials:"include"}).catch(()=>{});
    sessionStorage.removeItem("trace_admin_key");setAuthed(false);setKey("");setJob(null);setJobId("");
    setQuery(null);setVideo(null);setError("");setLoginError("");setAvailability(null);setAvailabilityError("");setOpenedAuto(false);setTab("manual");
  }
  async function startSearch(e:React.FormEvent){
    e.preventDefault();setError("");
    if(!availability?.configured){openSearch();return;}
    if(!query||!video){setError("Select both a query photograph and a CCTV recording.");return;}
    setBusy(true);
    try {
      const current=await readSearchAvailability();
      if(!current.configured){setAvailability(current);return;}
      const body=new FormData();body.append("query_image",query);body.append("video",video);
      const r=await fetch(`${API}/api/search/video?top_k=${topK}&frame_interval=${interval}&chunk_minutes=10`,{method:"POST",headers,body});
      const data=await r.json();if(!r.ok)throw new Error(data.detail||"Search could not be started");
      setJobId(data.job_id);setJob({job_id:data.job_id,status:data.status,candidates:[]});setTab("results");
    } catch(err){setError(err instanceof Error?err.message:"Upload failed");} finally{setBusy(false);}
  }
  useEffect(()=>{if(!authed||!jobId)return;let active=true;const poll=async()=>{try{const r=await fetch(API+`/api/jobs/${jobId}`,{headers});if(!r.ok)throw new Error("Unable to read search status");const data=await r.json();if(active){setJob(data);if(data.status==="completed"||data.status==="failed")return;}}catch(err){if(active)setError(err instanceof Error?err.message:"Status request failed");}};poll();const timer=window.setInterval(poll,2500);return()=>{active=false;window.clearInterval(timer)};},[authed,jobId,headers]);
  async function resumeSearch(){if(!jobId)return;setError("");try{const r=await fetch(API+`/api/jobs/${jobId}/resume`,{method:"POST",headers});const data=await r.json();if(!r.ok)throw new Error(data.detail||"Could not resume job");setJob({...job!,status:"queued",error:undefined});}catch(err){setError(err instanceof Error?err.message:"Resume failed");}}
  if(!authed)return <main className="login-shell"><div className="login-card"><div className="brand-mark"><Fingerprint size={24}/><span>TRACE<span className="slash"> / </span>OPS</span></div><p className="eyebrow">RESTRICTED ACCESS · REVIEW CONSOLE</p><h1>Secure sign in.</h1><p className="muted">Authorized personnel only. Use your configured administrator key.</p><form onSubmit={login}><label>ADMIN ACCESS KEY</label><input type="password" value={key} onChange={e=>setKey(e.target.value)} placeholder="Enter access key" required/><button className="primary full" type="submit"><LockKeyhole size={16}/> Authenticate</button></form>{loginError&&<p className="error">{loginError}</p>}<div className="login-foot"><ShieldCheck size={15}/> PRIVATE WORKSPACE · HUMAN REVIEW REQUIRED</div></div></main>;
  return <div className="app-shell"><aside className="sidebar"><div className="brand-mark"><Fingerprint size={23}/><span>TRACE<span className="slash"> / </span>OPS</span></div><div className="side-label">WORKSPACE</div><button className={tab==="manual"?"nav active":"nav"} onClick={()=>setTab("manual")}><Video size={17}/> Manual review</button><button className={tab==="automatic"?"nav active":"nav"} onClick={()=>{setOpenedAuto(true);setTab("automatic")}}><Search size={17}/> Automatic Missing Person Detection</button><button className={tab==="search"?"nav active":"nav"} onClick={openSearch}><Plus size={17}/> Experimental search</button><button className={tab==="results"?"nav active":"nav"} onClick={()=>setTab("results")}><FileSearch size={17}/> Search results</button><div className="side-bottom"><div className="secure"><ShieldCheck size={16}/><span>Admin session active</span><i/></div><button className="nav logout" onClick={logout}><LogOut size={16}/> Sign out</button></div></aside><main className="main"><header className="topbar"><div><span className="crumb">TRACE / WORKSPACE / </span><b>{tab==="manual"?"MANUAL REVIEW":tab==="automatic"?"AUTOMATIC DETECTION":tab==="search"?"NEW SEARCH":"RESULT REVIEW"}</b></div><div className="top-right"><span className="live-dot"/> SYSTEM READY <span className="divider-v"/> <span>ADMIN</span></div></header><section className="content"><div className="page-heading"><div><p className="eyebrow">INVESTIGATION WORKSPACE</p><h1>{tab==="manual"?"Review footage.":tab==="automatic"?"Automatic Missing Person Detection":tab==="search"?"Find a person.":"Search review."}</h1><p className="muted">{tab==="manual"?"Open an authorized recording, inspect frames, and save your observations.":tab==="automatic"?"Upload one reference photograph and one authorized recording.":tab==="search"?"Compare an authorized reference photograph against CCTV footage.":"Review ranked candidate appearances and source timestamps."}</p></div><div className="case-chip"><Activity size={15}/> PRIVATE INSTANCE</div></div><div hidden={tab!=="manual"}><ManualReview active={tab==="manual"}/></div><div hidden={tab!=="automatic"}>{authed&&openedAuto&&<AutomaticDetection api={API} headers={headers}/>}</div>{tab==="manual"||tab==="automatic"?null:tab==="search"&&!availability?.configured?<section className="panel upload-panel search-availability" aria-live="polite">
      <h2><ShieldCheck size={19}/>{availabilityError?"Configuration check failed":availability?"Experimental search unavailable":"Checking availability…"}</h2>
      <p className="muted">{availabilityError||availability?.message||"Checking the server before any media can be uploaded."}</p>
      <div className="search-availability-actions">
        <button className="primary" onClick={()=>setTab("manual")}><Video size={17}/> Open Manual Review</button>
        {(availability||availabilityError)&&<button className="secondary" onClick={openSearch}>Check again</button>}
      </div>
    </section>:tab==="search"?<div className="search-layout"><form className="panel upload-panel" onSubmit={startSearch}><p className="experimental-status muted">{availability?.message}</p><div className="panel-head"><div><span className="step">01</span><h2>Reference photograph</h2></div><span className="required">REQUIRED</span></div><label className={`dropzone ${dragging?"dragging":""}`} onDragOver={e=>{e.preventDefault();setDragging(true)}} onDragLeave={()=>setDragging(false)} onDrop={e=>{e.preventDefault();setDragging(false);acceptQuery(e.dataTransfer.files?.[0])}}><input type="file" accept="image/jpeg,image/png" onChange={e=>acceptQuery(e.target.files?.[0])}/>{queryPreview?<img className="query-preview" src={queryPreview} alt="Selected query face"/>:<UploadCloud size={24}/>}<b>{query?query.name:"Drop query image here or click to browse"}</b><span>{query?"Reference image ready · click to replace":"JPG or PNG · clear, front-facing face preferred"}</span>{query&&<button type="button" className="remove-file" onClick={e=>{e.preventDefault();e.stopPropagation();setQuery(null)}}>Remove image</button>}</label><div className="panel-head second"><div><span className="step">02</span><h2>CCTV recording</h2></div><span className="required">REQUIRED</span></div><label className="dropzone"><input type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/x-matroska" onChange={e=>setVideo(e.target.files?.[0]||null)}/><Video size={24}/><b>{video?video.name:"Select CCTV video"}</b><span>{video?`${(video.size/1024/1024).toFixed(1)} MB · ready`:"MP4, AVI, MOV, MKV"}</span></label><div className="settings-row"><div><label>RESULT COUNT</label><select value={topK} onChange={e=>setTopK(Number(e.target.value))}><option value={5}>Top 5 candidates</option><option value={10}>Top 10 candidates</option></select></div><div><label>FRAME SAMPLING</label><select value={interval} onChange={e=>setIntervalValue(Number(e.target.value))}><option value={10}>Every 10 frames</option><option value={15}>Every 15 frames</option><option value={30}>Every 30 frames</option><option value={60}>Every 60 frames</option></select></div></div>{error&&<p className="error">{error}</p>}<button className="primary full" disabled={busy} type="submit"><Search size={17}/>{busy?"Uploading…":"Start candidate search"}<ArrowUpRight size={16}/></button><p className="fine-print">Only upload footage you are legally authorized to process. Results are leads for trained human review, not identity confirmation.</p></form><div className="right-column"><div className="panel info-panel"><p className="eyebrow">PROCESS OVERVIEW</p><h2>From footage to review.</h2><div className="process-step"><span>01</span><div><b>Face detection</b><p>RetinaFace locates visible faces in sampled frames.</p></div></div><div className="process-step"><span>02</span><div><b>Feature comparison</b><p>ResNet50 embeddings are ranked by cosine similarity.</p></div></div><div className="process-step"><span>03</span><div><b>Human verification</b><p>Review the original context and timestamp before any action.</p></div></div></div><div className="notice"><ShieldCheck size={18}/><div><b>Privacy & safeguards</b><p>Keep access restricted. Retain source footage securely and document every review.</p></div></div></div></div>:<div className="panel results-panel">{error&&<p className="error">{error}</p>}<div className="results-title"><div><p className="eyebrow">JOB {jobId?jobId.slice(0,12).toUpperCase():"—"}</p><h2>Potential sightings</h2></div><span className={"status "+(job?.status||"idle")}>{job?.status||"NO JOB"}</span></div>{job?.status==="queued"||job?.status==="processing"?<div className="processing"><div className="spinner"/><h3>Analyzing CCTV footage</h3><p className="muted">Processing in saved 10-minute segments. Completed segments are retained if interrupted.</p>{job.total_chunks?<div className="chunk-progress"><div><b>{job.completed_chunks||0} / {job.total_chunks} segments</b><span>{job.current_chunk?`Working on segment ${job.current_chunk}`:"Preparing segments"}</span></div><div className="progress-track"><i style={{width:`${Math.round(((job.completed_chunks||0)/job.total_chunks)*100)}%`}}/></div></div>:null}</div>:null}{job?.status==="failed"?<><p className="error">{job.error||"Search failed."}</p><button className="secondary" onClick={resumeSearch}>Resume unfinished segments</button></>:null}{job?.status==="completed"&&<><div className="summary-strip"><div><span>TOP CANDIDATES</span><b>{job.candidates?.length||0}</b></div><div><span>SEARCH STATUS</span><b>Completed</b></div><div><span>RANKING</span><b>Cosine similarity</b></div></div>{job.candidates?.length?<div className="candidate-grid">{job.candidates.map(c=><article className="candidate" key={c.rank}><div className="candidate-image">{c.crop_url?<img src={API+c.crop_url} alt={`Candidate crop ${c.rank}`}/>:<Camera/>}<span>#{String(c.rank).padStart(2,"0")}</span></div><div className="candidate-body">{c.frame_url&&<a className="download-link" href={API+c.frame_url} target="_blank" rel="noreferrer"><img alt="Original CCTV frame" style={{width:"100%"}} src={API+c.frame_url}/>Open original frame</a>}<div className="candidate-score"><span>SIMILARITY SCORE</span><b>{(c.similarity*100).toFixed(1)}%</b></div><div className="meta"><span><Clock3 size={14}/> {stamp(c.timestamp)}</span><span>SEGMENT FRAME {c.frame}</span></div><div className="review-tag">REQUIRES HUMAN REVIEW</div></div></article>)}</div>:<p className="muted">{job.outcome==="not_found"?"PERSON NOT FOUND — No potential match was found in the sampled CCTV frames.":job.outcome==="no_faces"?"No usable faces detected in sampled footage.":"No verified search outcome available."}</p>}{job.annotated_video_url&&<div className="annotated-preview"><div className="annotated-heading"><b>Annotated CCTV recording</b><a className="download-link" href={API+job.annotated_video_url} target="_blank" rel="noreferrer"><ArrowUpRight size={15}/> Open / download</a></div><video controls preload="metadata" src={API+job.annotated_video_url}>Your browser does not support video playback.</video></div>}<p className="disclaimer">{job.note||"Similarity is a ranking signal only. It does not establish identity."}</p></>}{job?.output_summary&&<details className="logs"><summary>Processing log</summary><pre>{job.output_summary}</pre></details>}{!job&&<div className="empty"><FileSearch size={28}/><h3>No search selected</h3><p>Start a new search to see candidate results here.</p><button className="secondary" onClick={openSearch}>Create search</button></div>}</div>}</section></main></div>;
}
