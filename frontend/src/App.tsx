import { useEffect, useState, FormEvent } from "react";
import {
  ScanFace,
  LayoutDashboard,
  ScanSearch,
  Cctv,
  Film,
  History,
  Settings2,
  LogOut,
  ArrowUpRight,
  ArrowRight,
  UploadCloud,
  LockKeyhole,
  Trash2,
  ShieldCheck,
  Plus,
  ChevronRight,
  Activity,
  Video,
  X,
} from "lucide-react";
type Cam = { id: string; name: string; location: string };
type Recording = Cam & {
  camera: string;
  start: number;
  duration: number;
  expires: number;
};
type Summary = {
  id: string;
  name: string;
  status: string;
  error: string;
  created: number;
  count: number;
  done: number;
  total: number;
  videos: string[];
  threshold: number;
  fpm: number;
};
type Hit = {
  id: string;
  rank: number;
  camera: string;
  location: string;
  video: string;
  seconds: number;
  when: number;
  status: string;
  score: number;
  weak: boolean;
};
type Job = Summary & {
  results: Hit[];
  chunks: {
    video: string;
    start: number;
    end: number;
    position: number;
    status: string;
  }[];
  exports?: Record<string, string>;
};
type State = {
  jobs: Summary[];
  videos: Recording[];
  cameras: Cam[];
  device: string;
  checkpoint: boolean;
  events: [number, string, string][];
  days: number;
};
const pages = [
  "Overview",
  "New search",
  "Cameras",
  "Recordings",
  "Search history",
  "Settings",
];
const icons = [LayoutDashboard, ScanSearch, Cctv, Film, History, Settings2];
const date = (s: number) => new Date(s * 1000).toLocaleString();
const time = (s: number) =>
  [Math.floor(s / 3600), Math.floor(s / 60) % 60, Math.floor(s) % 60]
    .map((x) => String(x).padStart(2, "0"))
    .join(":") +
  "." +
  String(Math.floor(s * 1000) % 1000).padStart(3, "0");
const media = (id: string, name = "source") => "/api/media/" + id + "/" + name;
async function api(
  path: string,
  body?: FormData | object,
  method = body ? "POST" : "GET",
) {
  const form = body instanceof FormData;
  const r = await fetch("/api/" + path, {
    method,
    headers: {
      "X-Trace": "1",
      ...(!form && body ? { "Content-Type": "application/json" } : {}),
    },
    body: form ? body : JSON.stringify(body),
  });
  if (r.status === 401 && path !== "login")
    window.dispatchEvent(new Event("expired"));
  const data = await r.json();
  if (!r.ok)
    throw Error(
      Array.isArray(data.detail)
        ? data.detail[0].msg
        : data.detail || "Request failed",
    );
  return data;
}
function Brand() {
  return (
    <div className="brand">
      <ScanFace size={32} /> TRACE
    </div>
  );
}
function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div className="empty">
      <ScanSearch />
      {children}
    </div>
  );
}
export default function App() {
  const [data, set] = useState<State>(),
    [page, go] = useState(0),
    [err, error] = useState(""),
    [pending, busy] = useState(""),
    [checking, check] = useState(true);
  const [job, setJob] = useState<Job>(),
    [key, setJobId] = useState(""),
    [hit, setHit] = useState(""),
    [image, setImage] = useState<File>(),
    [preview, setPreview] = useState(""),
    [files, setFiles] = useState<File[]>([]);
  const [cam, setCamera] = useState(""),
    [min, setMinimum] = useState("-1"),
    [from, setFrom] = useState(""),
    [to, setTo] = useState(""),
    [limit, setLimit] = useState(5),
    [rank, setRank] = useState(100);
  const refresh = async () => set(await api("overview"));
  function reset() {
    set(undefined);
    go(0);
    setJob(undefined);
    setJobId("");
    setHit("");
    setImage(undefined);
    setFiles([]);
    error("");
  }
  function navigate(n: number) {
    go(n);
    error("");
    setHit("");
    window.scrollTo(0, 0);
  }
  function open(id: string) {
    setJobId(id);
    setJob(undefined);
    setCamera("");
    setMinimum("-1");
    setFrom("");
    setTo("");
    setLimit(5);
    setRank(100);
    navigate(6);
  }
  useEffect(() => {
    window.addEventListener("expired", reset);
    refresh()
      .catch(() => {})
      .finally(() => check(false));
    return () => window.removeEventListener("expired", reset);
  }, []);
  useEffect(() => {
    if (!image) {
      setPreview("");
      return;
    }
    const u = URL.createObjectURL(image);
    setPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [image]);
  useEffect(() => {
    if (!data) return;
    let active = true;
    async function poll() {
      try {
        const info = await api("overview");
        if (!active) return;
        set(info);
        if (page === 6 && key) {
          const j = await api("jobs/" + key);
          if (active) setJob(j);
        }
      } catch (e) {
        if (active) error(String(e));
      }
    }
    if (page === 6) poll();
    const t = setInterval(poll, page === 6 ? 2500 : 8000);
    return () => {
      active = false;
      clearInterval(t);
    };
  }, [!!data, page, key]);
  async function act(fn: () => Promise<void>) {
    busy("Working…");
    error("");
    try {
      await fn();
      await refresh();
    } catch (e) {
      error(e instanceof Error ? e.message : "Request failed");
    } finally {
      busy("");
    }
  }
  const submit =
    (fn: (f: FormData) => Promise<void>) => (e: FormEvent<HTMLFormElement>) => {
      e.preventDefault();
      const form = e.currentTarget;
      const f = new FormData(form);
      act(async () => {
        await fn(f);
        form.reset();
      });
    };
  const remove = (kind: string, id: string) => (
    <button
      className="icon"
      title={"Delete " + kind}
      onClick={() => {
        if (
          confirm("Permanently delete this " + kind + " and its stored files?")
        )
          act(async () => {
            await api(kind + "/" + id, undefined, "DELETE");
          });
      }}
    >
      <Trash2 size={16} />
    </button>
  );
  const alert = err && (
    <div role="alert">
      {err}
      <button className="icon" onClick={() => error("")}>
        <X size={16} />
      </button>
    </div>
  );
  if (checking) return <div className="login">Checking session…</div>;
  if (!data)
    return (
      <div className="login">
        <section>
          <Brand />
          <div className="eyebrow">
            <LockKeyhole size={14} /> Restricted workspace
          </div>
          <h1>Investigator sign in</h1>
          <p>Access recorded footage and review potential sightings.</p>
          {alert}
          <form
            onSubmit={submit(async (f) => {
              await api("login", Object.fromEntries(f));
            })}
          >
            <label>
              Administrator access key
              <input
                name="key"
                required
                type="password"
                autoComplete="current-password"
              />
            </label>
            <button disabled={!!pending}>
              {pending || "Sign in"} <ArrowRight />
            </button>
          </form>
          <small>Authorized access only · Activity is logged</small>
        </section>
      </div>
    );
  const { videos, cameras, jobs } = data;
  const rec = (id: string) => videos.find((v) => v.id === id);
  const status = (id: string) =>
    jobs.find((j) => j.videos.includes(id))?.status || "Ready";
  const rows = (list: Summary[]) =>
    list.length ? (
      list.map((j) => (
        <div className="row" key={j.id}>
          <button className="link grow" onClick={() => open(j.id)}>
            <img className="thumb" src={media(j.id, "reference.jpg")} />
            <span>
              {j.name}
              <small>{date(j.created)}</small>
            </span>
          </button>
          <span className={"tag " + j.status}>{j.status}</span>
          <small>
            {j.done}/{j.total} chunks · {j.count} leads
          </small>
          <button
            className="icon"
            title="View results"
            onClick={() => open(j.id)}
          >
            <ChevronRight />
          </button>
          {page === 4 && remove("job", j.id)}
        </div>
      ))
    ) : (
      <Empty>No searches yet. Add a recording to begin.</Empty>
    );
  const candidates =
    job?.results.filter(
      (r) =>
        (!cam || r.camera === cam) &&
        r.score >= Number(min) &&
        r.rank <= rank &&
        (!from || r.when * 1000 >= Date.parse(from)) &&
        (!to || r.when * 1000 < Date.parse(to) + 60000),
    ) || [];
  const selected = job?.results.find((r) => r.id === hit);
  const ref = media(key, "reference.jpg");
  const options = cameras.map((c) => (
    <option key={c.id} value={c.id}>
      {c.id} · {c.name}
    </option>
  ));
  const upload = (file: File) => {
    if (file && ["image/png", "image/jpeg", "image/webp"].includes(file.type)) {
      setImage(file);
      error("");
    } else error("Choose a JPG, PNG or WebP photograph.");
  };
  const change = async (path: string, body = {}) => {
    await api("jobs/" + key + "/" + path, body);
    setJob(await api("jobs/" + key));
  };
  const pct = job
    ? Math.round(
        (100 * job.chunks.reduce((n, c) => n + c.position - c.start, 0)) /
          job.chunks.reduce((n, c) => n + c.end - c.start, 0),
      )
    : 0;
  return (
    <div className="shell">
      <aside>
        <Brand />
        <div className="eyebrow">Investigation</div>
        <nav>
          {pages.map((p, i) => {
            const Icon = icons[i];
            return (
              <button
                key={p}
                className={(page === 6 ? 4 : page) === i ? "active" : ""}
                onClick={() => navigate(i)}
              >
                <Icon />
                {p}
              </button>
            );
          })}
        </nav>
        <div className="account">
          <ShieldCheck />
          Administrator
          <button
            className="icon"
            title="Sign out"
            onClick={async () => {
              try {
                await api("logout", {});
                reset();
              } catch {
                error("Sign out failed. Check the connection.");
              }
            }}
          >
            <LogOut />
          </button>
        </div>
      </aside>
      <main>
        <header>
          <span>
            Workspace / <b>{pages[page] || "Search results"}</b>
          </span>
          <span className="tag">
            <Activity /> API online
          </span>
        </header>
        <article>
          <div className="title">
            <div>
              <div className="eyebrow">
                Missing persons &nbsp; / &nbsp; Operations
              </div>
              <h1>
                {page === 6
                  ? selected
                    ? "Candidate verification"
                    : job?.name || "Loading search…"
                  : pages[page]}
              </h1>
            </div>
            {[0, 4].includes(page) && (
              <button onClick={() => navigate(1)}>
                <Plus />
                New search
              </button>
            )}
          </div>
          {alert}
          {pending && <div role="status">{pending}</div>}
          {!data.checkpoint && [0, 1, 5].includes(page) && (
            <div className="warning">
              <LockKeyhole />
              Recognition unavailable. Install checkpoints/resnet50_epoch67.pth
              on the server.
            </div>
          )}
          {page === 0 && (
            <>
              <div className="stats">
                {[
                  ["Cameras", cameras.length, 2],
                  ["Recordings", videos.length, 3],
                  ["Searches", jobs.length, 4],
                ].map(([label, value, n], i) => {
                  const Icon = [Cctv, Video, History][i];
                  return (
                    <button key={label} onClick={() => navigate(Number(n))}>
                      <Icon />
                      <ArrowUpRight />
                      <strong>{value}</strong>
                      {label}
                    </button>
                  );
                })}
              </div>
              <section>
                <h2>
                  Recent searches
                  <button className="link" onClick={() => navigate(4)}>
                    View all <ArrowRight />
                  </button>
                </h2>
                {rows(jobs.slice(0, 5))}
              </section>
              <section>
                <h2>
                  Camera directory
                  <button className="link" onClick={() => navigate(2)}>
                    Manage <ArrowRight />
                  </button>
                </h2>
                {cameras.length ? (
                  cameras.slice(0, 5).map((c) => (
                    <div className="row" key={c.id}>
                      <Cctv />
                      <code>{c.id}</code>
                      <b>{c.name}</b>
                      {c.location}
                      <small>
                        {videos.filter((v) => v.camera === c.id).length}{" "}
                        recordings
                      </small>
                    </div>
                  ))
                ) : (
                  <Empty>
                    Register a camera to organize footage by location.
                  </Empty>
                )}
              </section>
            </>
          )}
          {page === 2 && (
            <>
              <section>
                <h2>Register camera</h2>
                <form
                  className="inline"
                  onSubmit={submit(async (f) => {
                    await api("cameras", Object.fromEntries(f));
                  })}
                >
                  <label>
                    Camera ID
                    <input
                      name="id"
                      required
                      pattern="[a-zA-Z0-9_\-]{1,32}"
                      maxLength={32}
                    />
                  </label>
                  <label>
                    Camera name
                    <input name="name" required />
                  </label>
                  <label>
                    Location
                    <input name="location" required />
                  </label>
                  <button disabled={!!pending}>Register</button>
                </form>
              </section>
              <section>
                <h2>
                  Directory
                  <button className="link" onClick={() => navigate(3)}>
                    Upload footage <ArrowRight />
                  </button>
                </h2>
                {cameras.length ? (
                  cameras.map((c) => (
                    <div key={c.id} className="row">
                      <Cctv />
                      <code>{c.id}</code>
                      <b>{c.name}</b>
                      <span className="grow">{c.location}</span>
                      {remove("camera", c.id)}
                    </div>
                  ))
                ) : (
                  <Empty>No cameras registered.</Empty>
                )}
              </section>
            </>
          )}
          {page === 3 && (
            <>
              <section>
                <h2>Import recordings</h2>
                {!cameras.length ? (
                  <button onClick={() => navigate(2)}>Register a camera</button>
                ) : (
                  <form
                    onSubmit={submit(async (f) => {
                      for (const [i, file] of files.entries()) {
                        busy(
                          "Uploading " +
                            (i + 1) +
                            " of " +
                            files.length +
                            " · " +
                            file.name,
                        );
                        const body = new FormData();
                        body.set("camera", String(f.get("camera" + i)));
                        body.set(
                          "start",
                          new Date(String(f.get("start" + i))).toISOString(),
                        );
                        body.set("file", file);
                        await api("videos", body);
                        await refresh();
                      }
                      setFiles([]);
                    })}
                  >
                    <label
                      className="drop"
                      onDragOver={(e) => e.preventDefault()}
                      onDrop={(e) => {
                        e.preventDefault();
                        setFiles([...Array.from(e.dataTransfer.files)]);
                      }}
                    >
                      <UploadCloud />
                      Drop recordings here or browse
                      <input
                        type="file"
                        multiple
                        accept=".mp4,.mov,.mkv,.avi"
                        onChange={(e) =>
                          setFiles(Array.from(e.target.files || []))
                        }
                      />
                    </label>
                    {files.map((f, i) => (
                      <div key={i} className="inline">
                        <b>{f.name}</b>
                        <label>
                          Camera<select name={"camera" + i}>{options}</select>
                        </label>
                        <label>
                          Recording start · local time
                          <input
                            required
                            type="datetime-local"
                            step="1"
                            name={"start" + i}
                          />
                        </label>
                      </div>
                    ))}
                    <button disabled={!files.length || !!pending}>
                      Upload recordings
                    </button>
                  </form>
                )}
              </section>
              <section>
                <h2>Footage library</h2>
                {videos.length ? (
                  videos.map((v) => (
                    <div className="row" key={v.id}>
                      <Film />
                      <span className="grow">
                        <b>{v.name}</b>
                        <small>
                          {v.camera} · {v.location} · {date(v.start)}
                        </small>
                      </span>
                      <code>{time(v.duration)}</code>
                      <span className="tag">{status(v.id)}</span>
                      <a href={media(v.id)} target="_blank">
                        Original ↗
                      </a>
                      {remove("video", v.id)}
                    </div>
                  ))
                ) : (
                  <Empty>No recordings uploaded.</Empty>
                )}
              </section>
            </>
          )}
          {page === 1 && (
            <form
              onSubmit={submit(async (f) => {
                if (!image || !f.has("videos"))
                  throw Error("Select a reference and at least one recording.");
                f.set("reference", image);
                const j = await api("jobs", f);
                setImage(undefined);
                open(j.id);
              })}
            >
              <div className="cols">
                <section>
                  <h2>01 &nbsp; Reference photograph</h2>
                  <label
                    className="drop photo"
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      upload(e.dataTransfer.files[0]);
                    }}
                  >
                    {preview ? (
                      <img src={preview} alt="Reference preview" />
                    ) : (
                      <ScanFace size={46} />
                    )}
                    Drop or choose a photo
                    <small>One visible face · JPG, PNG or WebP · 20 MB</small>
                    <input
                      type="file"
                      accept="image/jpeg,image/png,image/webp"
                      onChange={(e) =>
                        e.target.files?.length && upload(e.target.files[0])
                      }
                    />
                  </label>
                </section>
                <section>
                  <h2>02 &nbsp; Search parameters</h2>
                  <label>
                    Case reference
                    <input required maxLength={80} name="name" />
                  </label>
                  <div className="inline">
                    <label>
                      Frames / minute
                      <input
                        type="number"
                        name="fpm"
                        min="1"
                        max="600"
                        defaultValue="6"
                      />
                    </label>
                    <label>
                      Min. cosine
                      <input
                        type="number"
                        name="threshold"
                        min="-1"
                        max="1"
                        step=".01"
                        defaultValue=".5"
                      />
                    </label>
                  </div>
                  <p>
                    Sampling can miss brief appearances. The threshold is
                    uncalibrated.
                  </p>
                </section>
              </div>
              <section>
                <h2>03 &nbsp; Select footage</h2>
                {videos.length ? (
                  videos.map((v) => (
                    <label className="row" key={v.id}>
                      <input type="checkbox" name="videos" value={v.id} />
                      <code>{v.camera}</code>
                      {v.location}
                      <b>{v.name}</b>
                      <small>{date(v.start)}</small>
                    </label>
                  ))
                ) : (
                  <button type="button" onClick={() => navigate(3)}>
                    Add recordings
                  </button>
                )}
              </section>
              <button
                disabled={!!pending || !data.checkpoint || !videos.length}
              >
                <ScanSearch />
                Start search
              </button>
            </form>
          )}
          {page === 4 && <section>{rows(jobs)}</section>}
          {page === 5 && (
            <>
              <section>
                <h2>Server configuration</h2>
                {[
                  ["Recognition", "ResNet-50 · 512 dimensions"],
                  [
                    "Checkpoint",
                    data.checkpoint
                      ? "Present · validated at inference"
                      : "Missing",
                  ],
                  ["Compute", data.device],
                  ["Media retention", data.days + " days from upload"],
                  ["Session", "8 hours"],
                  ["Chunk duration", "10 minutes"],
                ].map(([a, b]) => (
                  <div className="row" key={a}>
                    <b className="grow">{a}</b>
                    <code>{b}</code>
                  </div>
                ))}
                <p>
                  Managed through server environment variables. A search expires
                  with its earliest recording.
                </p>
              </section>
              <section>
                <h2>Access log</h2>
                {data.events.map(([ts, event, id], i) => (
                  <div key={i} className="row">
                    <small>{date(ts)}</small>
                    {event}
                    <code>{id.slice(0, 12)}</code>
                  </div>
                ))}
              </section>
            </>
          )}
          {page === 6 && job && (
            <>
              <div className="warning">
                <ShieldCheck />
                Cosine similarity is not a probability. Verify every lead
                independently before taking action.
              </div>
              {selected ? (
                <>
                  <button className="link" onClick={() => setHit("")}>
                    ← All results
                  </button>
                  <section>
                    <h2>
                      Rank #{selected.rank} · {selected.score.toFixed(4)} cosine{" "}
                      <span className="tag">{selected.status}</span>
                    </h2>
                    <div className="cols">
                      <div>
                        <small>Reference</small>
                        <img className="large" src={ref} />
                      </div>
                      <div>
                        <small>CCTV crop</small>
                        <img
                          className="large"
                          src={media(key, hit + "-crop.jpg")}
                        />
                      </div>
                    </div>
                    <p>
                      {selected.camera} · {selected.location} ·{" "}
                      {date(selected.when)} · {time(selected.seconds)}
                    </p>
                    {selected.weak && (
                      <p>
                        Small, clipped or incomplete detection. Check the
                        original carefully.
                      </p>
                    )}
                    <div className="actions">
                      {["Approved lead", "Needs Review", "Rejected"].map(
                        (s, i) => (
                          <button
                            key={s}
                            className={i ? "secondary" : ""}
                            disabled={!!pending || selected.status === s}
                            onClick={() =>
                              act(() => change("review/" + hit, { status: s }))
                            }
                          >
                            {i ? s : "Approve as lead"}
                          </button>
                        ),
                      )}
                    </div>
                  </section>
                  <section>
                    <h2>
                      Annotated frame
                      <a href={media(key, hit + "-frame.jpg")} download>
                        Download
                      </a>
                    </h2>
                    <img
                      className="full"
                      src={media(key, hit + "-frame.jpg")}
                    />
                    <h2>
                      Original · {rec(selected.video)?.name}
                      <a
                        href={media(selected.video)}
                        download={rec(selected.video)?.name}
                      >
                        Download
                      </a>
                    </h2>
                    <video
                      controls
                      src={media(selected.video) + "#t=" + selected.seconds}
                    />
                  </section>
                </>
              ) : (
                <>
                  <section>
                    <div className="row">
                      <img className="thumb" src={ref} />
                      <div className="grow">
                        <b>
                          {job.status} · {pct}%
                        </b>
                        <small>
                          {job.videos.length} recordings · {job.fpm} frames/min
                          · minimum {job.threshold}
                        </small>
                      </div>
                      {job.status === "failed" && (
                        <button onClick={() => act(() => change("resume"))}>
                          Resume
                        </button>
                      )}
                    </div>
                    <progress max="100" value={pct} />
                    {job.error && <p>{job.error}</p>}
                    <details>
                      <summary>
                        Processing log · {job.chunks.length} chunks
                      </summary>
                      {job.chunks.map((c, i) => (
                        <div className="row" key={i}>
                          <code>{rec(c.video)?.camera}</code>
                          {rec(c.video)?.name}
                          <code>
                            {time(c.start)} – {time(c.end)}
                          </code>
                          {c.status}
                        </div>
                      ))}
                    </details>
                  </section>
                  {job.status === "completed" && (
                    <>
                      <section>
                        <h2>
                          Candidate sightings{" "}
                          <small>{candidates.length} results</small>
                        </h2>
                        <div className="inline filters">
                          <label>
                            Camera
                            <select
                              value={cam}
                              onChange={(e) => setCamera(e.target.value)}
                            >
                              <option value="">All cameras</option>
                              {options}
                            </select>
                          </label>
                          <label>
                            From
                            <input
                              type="datetime-local"
                              value={from}
                              onChange={(e) => setFrom(e.target.value)}
                            />
                          </label>
                          <label>
                            Until
                            <input
                              type="datetime-local"
                              value={to}
                              onChange={(e) => setTo(e.target.value)}
                            />
                          </label>
                          <label>
                            Min. cosine
                            <input
                              type="number"
                              min="-1"
                              max="1"
                              step=".01"
                              value={min}
                              onChange={(e) => setMinimum(e.target.value)}
                            />
                          </label>
                          <label>
                            Max rank
                            <input
                              type="number"
                              min="1"
                              max="100"
                              value={rank}
                              onChange={(e) => setRank(+e.target.value)}
                            />
                          </label>
                        </div>
                        {candidates.length ? (
                          candidates.slice(0, limit).map((r) => (
                            <div className="row" key={r.id}>
                              <code>#{r.rank}</code>
                              <img
                                className="thumb"
                                alt="Reference"
                                src={ref}
                              />
                              <img
                                className="thumb"
                                alt="CCTV"
                                src={media(key, r.id + "-crop.jpg")}
                              />
                              <span className="grow">
                                <b>
                                  {r.camera} · {r.location}
                                </b>
                                <small>
                                  {date(r.when)} · {time(r.seconds)}
                                </small>
                              </span>
                              <code>{r.score.toFixed(4)}</code>
                              <span className="tag">{r.status}</span>
                              <button
                                className="secondary"
                                onClick={() => {
                                  setHit(r.id);
                                  window.scrollTo(0, 0);
                                }}
                              >
                                Review
                              </button>
                            </div>
                          ))
                        ) : (
                          <Empty>No candidates meet these filters.</Empty>
                        )}
                        {candidates.length > limit && (
                          <button
                            className="link"
                            onClick={() => setLimit(limit + 10)}
                          >
                            Show more
                          </button>
                        )}
                      </section>
                    </>
                  )}
                </>
              )}
              {job.status === "completed" && (
                <section>
                  <h2>Annotated recordings</h2>
                  <p>
                    Boxes appear on sampled frames only. Exports omit audio.
                  </p>
                  {job.results.length > 0 && (
                    <details>
                      <summary>Ranked frame reel</summary>
                      <video
                        controls
                        preload="none"
                        src={media(key, "review.mp4")}
                      />
                      <a href={media(key, "review.mp4")} download>
                        Download reel
                      </a>
                    </details>
                  )}
                  {job.videos
                    .filter((id) => !selected || selected.video === id)
                    .map((id) => {
                      const s = job.exports?.[id];
                      return (
                        <div className="row" key={id}>
                          <b className="grow">
                            {rec(id)?.camera} · {rec(id)?.name}
                          </b>
                          <a href={media(id)} target="_blank">
                            Original ↗
                          </a>
                          {s === "ready" ? (
                            <>
                              <a href={media(key, id + ".mp4")} target="_blank">
                                Annotated ↗
                              </a>
                              <a href={media(key, id + ".mp4")} download>
                                Download
                              </a>
                            </>
                          ) : (
                            <button
                              disabled={
                                !!pending || s === "running" || s === "queued"
                              }
                              onClick={() => act(() => change("export/" + id))}
                            >
                              {s === "failed"
                                ? "Retry export"
                                : s || "Generate video"}
                            </button>
                          )}
                        </div>
                      );
                    })}
                </section>
              )}
            </>
          )}
        </article>
      </main>
    </div>
  );
}
