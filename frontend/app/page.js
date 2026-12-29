import { useEffect, useRef, useState } from "react";

const API = "http://localhost:8000";
const COLOR = { high: "#c62828", medium: "#e08600", low: "#2e7d32" };

export default function Page() {
  const [file, setFile] = useState(null), [url, setUrl] = useState("");
  const [pos, setPos] = useState(null), [result, setResult] = useState(null);
  const [reports, setReports] = useState([]), [msg, setMsg] = useState("");
  const [busy, setBusy] = useState(false), [ready, setReady] = useState(false);
  const el = useRef(null), map = useRef(null);

  const load = () => fetch(`${API}/reports`).then(r => r.json()).then(setReports)
    .catch(() => setMsg("Cannot reach the backend on port 8000."));

  useEffect(() => {
    let gone = false;
    import("leaflet").then(({ default: L }) => {
      if (gone) return;
      const m = L.map(el.current).setView([31.42, 73.08], 12);
      L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "© OpenStreetMap" }).addTo(m);
      m.on("click", e => setPos({ lat: e.latlng.lat, lon: e.latlng.lng }));
      map.current = { m, L, layer: L.layerGroup().addTo(m) };
      setReady(true);
    });
    load();
    return () => { gone = true; map.current?.m.remove(); map.current = null; };
  }, []);

  useEffect(() => {
    if (!ready) return;
    const { L, layer } = map.current;
    layer.clearLayers();
    reports.forEach(r => L.circleMarker([r.lat, r.lon], { color: COLOR[r.severity] }).addTo(layer));
    if (pos) L.circleMarker([pos.lat, pos.lon], { color: "#1d2329", radius: 5 }).addTo(layer);
  }, [reports, pos, ready]);

  async function analyze() {
    setBusy(true); setMsg(""); setResult(null);
    const body = new FormData();
    body.append("photo", file); body.append("lat", pos.lat); body.append("lon", pos.lon);
    try {
      const r = await fetch(`${API}/analyze`, { method: "POST", body });
      if (!r.ok) throw new Error();
      setResult(await r.json());
    } catch { setMsg("Analysis failed. Check the backend and the photo."); }
    setBusy(false);
  }

  async function approve() {
    const r = await fetch(`${API}/reports/${result.id}/approve`, { method: "POST" });
    if (!r.ok) return setMsg("Could not approve the report.");
    setResult({ ...result, status: "approved" }); load();
  }

  const card = { background: "#fff", padding: 16, borderRadius: 6, marginTop: 12 };
  return (
    <main style={{ maxWidth: 640, margin: "auto", padding: 16 }}>
      <h1 style={{ borderBottom: "6px dashed #f2b705", paddingBottom: 8 }}>RoadSense</h1>
      <input type="file" accept="image/*" onChange={e => {
        const f = e.target.files[0];
        setFile(f); setResult(null); setUrl(f ? URL.createObjectURL(f) : "");
      }} />
      <p>
        <button onClick={() => navigator.geolocation.getCurrentPosition(
          p => setPos({ lat: p.coords.latitude, lon: p.coords.longitude }),
          () => setMsg("Location unavailable. Tap the map instead."))}>Use my location</button>{" "}
        {pos ? `${pos.lat.toFixed(5)}, ${pos.lon.toFixed(5)}` : "or tap the map to pin it"}
      </p>
      <div ref={el} style={{ height: 300 }} />
      <p><button disabled={!file || !pos || busy} onClick={analyze}>{busy ? "Analyzing…" : "Analyze photo"}</button></p>
      {msg && <p role="alert">{msg}</p>}
      {url && (
        <div style={{ position: "relative" }}>
          <img src={url} alt="Uploaded road" style={{ width: "100%", display: "block" }} />
          {result?.detections.map((d, i) => (
            <div key={i} style={{ position: "absolute", left: `${d.box[0]*100}%`, top: `${d.box[1]*100}%`,
              width: `${(d.box[2]-d.box[0])*100}%`, height: `${(d.box[3]-d.box[1])*100}%`,
              border: `2px ${d.confidence < 0.4 ? "dashed" : "solid"} #f2b705` }}>
              <span style={{ background: "#1d2329", color: "#fff", fontSize: 12 }}>
                {d.confidence < 0.4 ? "uncertain: " : ""}{d.type.replace("_", " ")} {Math.round(d.confidence*100)}%
              </span>
            </div>
          ))}
        </div>
      )}
      {result && (
        <div style={card}>
          {result.status === "need_clearer_photo" ? result.message : <>
            <h2 style={{ color: COLOR[result.severity] }}>{result.severity} priority ({result.priority}/100)</h2>
            <p>{result.justification}</p>
            <textarea rows={6} style={{ width: "100%" }} defaultValue={result.complaint} />
            <button disabled={result.status === "approved"} onClick={approve}>
              {result.status === "approved" ? "Approved" : "Approve report"}
            </button>
          </>}
        </div>
      )}
      <h2>Repair queue</h2>
      {reports.length === 0 && <p>No approved reports yet.</p>}
      {reports.map(r => (
        <div key={r.id} style={{ ...card, borderLeft: `8px solid ${COLOR[r.severity]}` }}>
          {r.priority}/100: {r.place.address || `${r.lat}, ${r.lon}`}
        </div>
      ))}
    </main>
  );
}
