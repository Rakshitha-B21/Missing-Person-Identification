import { useEffect, useRef, useState } from "react";
import { Camera, Clock3, Download, FileVideo, Flag, ShieldCheck, Trash2 } from "lucide-react";
import "./manual-review.css";

type Recording = { id: number; name: string; url: string };
type Bookmark = {
  id: number;
  recordingId: number;
  recording: string;
  seconds: number;
  image: string;
  note: string;
};

const MAX_BOOKMARKS = 100;
const MAX_SNAPSHOT_SIDE = 1280;

function timestamp(seconds: number) {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  const ms = Math.round(seconds * 1000);
  const hours = Math.floor(ms / 3600000);
  const minutes = Math.floor((ms % 3600000) / 60000);
  const wholeSeconds = Math.floor((ms % 60000) / 1000);
  const fraction = ms % 1000;
  return [hours, minutes, wholeSeconds].map(n => String(n).padStart(2, "0")).join(":") + "." + String(fraction).padStart(3, "0");
}

export default function ManualReview({ active }: { active: boolean }) {
  const player = useRef<HTMLVideoElement>(null);
  const sequence = useRef(0);
  const [recording, setRecording] = useState<Recording | null>(null);
  const [opened, setOpened] = useState<{ id: number; name: string }[]>([]);
  const [bookmarks, setBookmarks] = useState<Bookmark[]>([]);
  const [completed, setCompleted] = useState<number[]>([]);
  const [position, setPosition] = useState(0);
  const [duration, setDuration] = useState(0);
  const [step, setStep] = useState(5);
  const [ready, setReady] = useState(false);
  const [seeking, setSeeking] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    const url = recording?.url;
    return () => { if (url) URL.revokeObjectURL(url); };
  }, [recording?.url]);

  useEffect(() => {
    if (!active) player.current?.pause();
  }, [active]);

  function openRecording(file?: File) {
    if (!file) return;
    player.current?.pause();
    setError("");
    setReady(false);
    setSeeking(false);
    setPosition(0);
    setDuration(0);
    const selected = { id: ++sequence.current, name: file.name, url: URL.createObjectURL(file) };
    setRecording(selected);
    setOpened(previous => [...previous, { id: selected.id, name: selected.name }]);
  }

  function moveTo(seconds: number) {
    const video = player.current;
    if (!video || !ready || !Number.isFinite(video.duration)) return;
    video.pause();
    video.currentTime = Math.max(0, Math.min(seconds, video.duration));
    setPosition(video.currentTime);
  }

  function bookmarkFrame() {
    const video = player.current;
    if (!recording || !video || !ready || video.seeking || video.readyState < 2) return;
    if (bookmarks.length >= MAX_BOOKMARKS) {
      setError("The session has 100 bookmarks. Download and remove some before adding more.");
      return;
    }
    video.pause();
    if (!video.videoWidth || !video.videoHeight) {
      setError("No decoded video frame is available.");
      return;
    }
    const canvas = document.createElement("canvas");
    const scale = Math.min(1, MAX_SNAPSHOT_SIDE / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
    canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
    const context = canvas.getContext("2d");
    if (!context) {
      setError("This browser cannot capture a frame.");
      return;
    }
    try {
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const item: Bookmark = {
        id: ++sequence.current,
        recordingId: recording.id,
        recording: recording.name,
        seconds: video.currentTime,
        image: canvas.toDataURL("image/jpeg", 0.92),
        note: "",
      };
      setBookmarks(previous => [...previous, item]);
      setCompleted(previous => previous.filter(id => id !== recording.id));
      setError("");
    } catch {
      setError("Could not capture this frame.");
    }
  }

  function downloadNotes() {
    const report = {
      created_at: new Date().toISOString(),
      review_type: "manual_frame_bookmarks",
      recordings: opened.map(item => ({
        recording_id: item.id,
        file_name: item.name,
        review_status: completed.includes(item.id) ? "reviewer_marked_complete" : "in_progress",
        bookmarked_frames: bookmarks.filter(bookmark => bookmark.recordingId === item.id).length,
      })),
      notes: bookmarks.map(({ id, recordingId, recording, seconds, note }) => ({
        bookmark_id: id, recording_id: recordingId, recording, elapsed_seconds: seconds,
        elapsed_time: timestamp(seconds), note,
      })),
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "trace-review-notes.json";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const currentCount = recording ? bookmarks.filter(b => b.recordingId === recording.id).length : 0;
  const isComplete = recording ? completed.includes(recording.id) : false;

  return <div className="manual-review">
    <div className="manual-layout">
      <section className="panel manual-player-panel" aria-label="Recording review">
        <div className="manual-panel-header">
          <h2>Recording</h2>
          <label className="manual-file-button secondary">
            <FileVideo size={16}/> {recording ? "Choose another video" : "Choose video"}
            <input aria-label="Choose video" type="file" accept="video/*,.mp4,.webm,.mov,.avi,.mkv,.m4v" onChange={event => {
              openRecording(event.target.files?.[0]);
              event.target.value = "";
            }}/>
          </label>
        </div>
        {recording ? <>
          <div className="manual-recording-name" title={recording.name}>{recording.name}</div>
          <video key={recording.id} ref={player} controls playsInline preload="metadata" src={recording.url}
            onLoadedMetadata={event => setDuration(event.currentTarget.duration)}
            onLoadedData={() => setReady(true)}
            onTimeUpdate={event => setPosition(event.currentTarget.currentTime)}
            onSeeking={() => setSeeking(true)}
            onSeeked={event => { setSeeking(false); setPosition(event.currentTarget.currentTime); }}
            onError={() => { setReady(false); setError("This recording could not be played. Try a browser-compatible MP4 or WebM file."); }}/>
          <div className="manual-time" aria-live="off">
            <Clock3 size={16}/> <b>{timestamp(position)}</b><span> / {timestamp(duration)}</span>
          </div>
          <div className="manual-controls">
            <label>Seek step <select aria-label="Seek step" value={step} onChange={event => setStep(Number(event.target.value))}>
              <option value={1}>1 second</option>
              <option value={5}>5 seconds</option>
              <option value={10}>10 seconds</option>
              <option value={30}>30 seconds</option>
            </select></label>
            <button className="secondary" disabled={!ready || seeking} onClick={() => moveTo((player.current?.currentTime || 0) - step)}>{step}s back</button>
            <button className="secondary" disabled={!ready || seeking} onClick={() => moveTo((player.current?.currentTime || 0) + step)}>{step}s forward</button>
            <button className="primary" disabled={!ready || seeking || bookmarks.length >= MAX_BOOKMARKS} onClick={bookmarkFrame}><Camera size={16}/> Bookmark frame</button>
          </div>
          <div className="manual-completion">
            <div><h3>{isComplete ? "Review marked complete" : "Review in progress"}</h3><p className="muted">{currentCount} frame{currentCount === 1 ? "" : "s"} bookmarked from this recording. {isComplete && currentCount === 0 ? "No frames were bookmarked by the reviewer." : ""}</p></div>
            <button className="secondary" disabled={!ready} onClick={() => setCompleted(previous => isComplete ? previous.filter(id => id !== recording.id) : [...previous, recording.id])}><Flag size={15}/>{isComplete ? "Reopen review" : "Mark review complete"}</button>
          </div>
        </> : <label className="dropzone manual-empty">
          <FileVideo size={34}/><b>Open a local video</b><span>MP4 or WebM recommended</span>
          <input aria-label="Open local video" type="file" accept="video/*,.mp4,.webm,.mov,.avi,.mkv,.m4v" onChange={event => {
            openRecording(event.target.files?.[0]); event.target.value = "";
          }}/>
        </label>}
        {error && <p role="alert" className="error">{error}</p>}
      </section>
      <aside className="panel manual-guidance">
        <h2><ShieldCheck size={17}/> Private review</h2>
        <p>Video and bookmarks stay in this browser session. No face matching or biometric processing takes place.</p>
        <p>Use playback controls to review footage, bookmark relevant frames, and write your own observations.</p>
        <p>Frame times are elapsed playback time, not camera wall-clock time. Bookmarks are preview images, not forensic originals.</p>
        <p>Download anything you need before signing out or reloading the page.</p>
      </aside>
    </div>
    <section className="panel manual-bookmarks" aria-label="Bookmarked frames">
      <div className="manual-panel-header">
        <div><h2>Bookmarked frames</h2><p className="muted">{bookmarks.length} / {MAX_BOOKMARKS} saved in this session</p></div>
        {opened.length > 0 && <button className="secondary" onClick={downloadNotes}><Download size={15}/> Download notes</button>}
      </div>
      {bookmarks.length === 0 ? <p className="manual-bookmarks-empty muted">Pause or seek to a frame, then select Bookmark frame.</p> :
        <div className="manual-bookmark-grid">
          {bookmarks.map(item => <article className="candidate" key={item.id}>
            <div className="manual-frame-image">
              <img src={item.image} alt={"Bookmarked frame at " + timestamp(item.seconds)}/>
            </div>
            <div className="candidate-body">
              <b className="manual-frame-time">{timestamp(item.seconds)}</b>
              <p className="manual-recording-name" title={item.recording}>{item.recording}</p>
              <label className="manual-note-label">Observation
                <textarea aria-label={"Observation at " + timestamp(item.seconds)} rows={2} maxLength={1000} value={item.note} placeholder="Add a review note" onChange={event =>
                  setBookmarks(previous => previous.map(b => b.id === item.id ? { ...b, note: event.target.value } : b))}/>
              </label>
              <div className="manual-frame-actions">
                {recording?.id === item.recordingId && <button className="secondary" disabled={!ready} onClick={() => moveTo(item.seconds)}>Open time</button>}
                <a className="secondary" href={item.image} download={"trace-frame-" + item.id + ".jpg"}><Download size={14}/> Image</a>
                <button className="secondary" aria-label={"Remove bookmark " + timestamp(item.seconds)} onClick={() => {
                  setBookmarks(previous => previous.filter(b => b.id !== item.id));
                  setCompleted(previous => previous.filter(id => id !== item.recordingId));
                }}><Trash2 size={14}/></button>
              </div>
            </div>
          </article>)}
        </div>}
    </section>
  </div>;
}
