const { useState, useEffect } = React;

function BarList({ items, maxVal = 1.0, suffix = "" }) {
  return (
    <div>
      {items.map((item) => (
        <div className="bar-row" key={item.label}>
          <span>{item.label}</span>
          <div className="bar-track">
            <div
              className="bar-fill"
              style={{ width: `${Math.max(0, Math.min(100, (item.value / maxVal) * 100))}%` }}
            />
          </div>
          <span>{item.value}{suffix}</span>
        </div>
      ))}
    </div>
  );
}

function SpectrumSVG({ bandNames, wavelengths, normMeans, rawMeans }) {
  if (!normMeans || normMeans.length === 0) return null;
  const w = 520, h = 210, padL = 44, padR = 16, padT = 18, padB = 34;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const maxY = Math.max(1.0, ...normMeans);
  const pts = normMeans.map((v, i) => {
    const x = normMeans.length === 1 ? padL + plotW / 2 : padL + (i / (normMeans.length - 1)) * plotW;
    const y = padT + (1 - v / maxY) * plotH;
    return { x, y, v, name: bandNames[i], wl: wavelengths[i], raw: rawMeans[i] };
  });
  const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${w} ${h}`} aria-label="Spectral signature chart">
      <line x1={padL} y1={padT} x2={padL} y2={padT + plotH} stroke="currentColor" strokeOpacity="0.3" />
      <line x1={padL} y1={padT + plotH} x2={padL + plotW} y2={padT + plotH} stroke="currentColor" strokeOpacity="0.3" />
      {[0, 0.5, 1.0].map((t) => {
        const yy = padT + (1 - t) * plotH;
        return (
          <g key={t}>
            <line x1={padL} y1={yy} x2={padL + plotW} y2={yy} stroke="currentColor" strokeOpacity="0.1" />
            <text x={padL - 6} y={yy + 3} textAnchor="end" fill="currentColor" fontSize="10">{t.toFixed(1)}</text>
          </g>
        );
      })}
      <polyline fill="none" stroke="#3b82f6" strokeWidth="2.5" points={poly} />
      {pts.map((p) => (
        <g key={p.name}>
          <circle cx={p.x} cy={p.y} r="4" fill="#3b82f6">
            <title>{`${p.name} (${p.wl} nm): norm=${p.v}, raw=${p.raw}`}</title>
          </circle>
          <text x={p.x} y={h - 14} textAnchor="middle" fill="currentColor" fontSize="9">
            {String(p.name).split(" ")[0]}
          </text>
        </g>
      ))}
    </svg>
  );
}

function AnalysisResultsView({ data }) {
  if (!data) return null;
  const topProbs = Object.entries(data.probabilities || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .map(([label, val]) => ({ label, value: Number((val * 100).toFixed(1)) }));

  const igItems = (data.xai?.band_labels || []).map((b, i) => ({
    label: b.split(" ")[0],
    value: Number(((data.xai.band_share[i] || 0) * 100).toFixed(1)),
  }));

  return (
    <div>
      <div className="grid-4">
        <div className="card">
          <div className="stat-label">Predicted Land Cover</div>
          <div className="stat-val" style={{ fontSize: 20 }}>{data.predicted_class}</div>
          <div className="stat-sub">Confidence: {(data.confidence * 100).toFixed(2)}% · Entropy: {data.entropy}</div>
        </div>
        <div className="card">
          <div className="stat-label">Spectral Mode</div>
          <div className="stat-val" style={{ fontSize: 20 }}>{data.band_count} Bands</div>
          <div className="stat-sub">{data.input_mode}</div>
        </div>
        <div className="card">
          <div className="stat-label">Detected Bounding Boxes</div>
          <div className="stat-val" style={{ fontSize: 20 }}>{(data.detections?.boxes || []).length}</div>
          <div className="stat-sub">OpenCV + PyTorch region classifier</div>
        </div>
        <div className="card">
          <div className="stat-label">Export Analysis Report</div>
          <div className="controls" style={{ marginTop: 8, marginBottom: 0 }}>
            <a className="btn-link" href={`/api/reports/analysis/${data.analysis_id}?format=html`} target="_blank" rel="noreferrer">Download HTML</a>
            <a className="btn-link" href={`/api/reports/analysis/${data.analysis_id}?format=json`} target="_blank" rel="noreferrer">JSON</a>
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Available Spectral Bands ({data.band_count})</h2>
        <div className="chip-row">
          {(data.available_bands || []).map((b) => (
            <span className="chip" key={b}>{b}</span>
          ))}
        </div>
      </div>

      <div className="card">
        <h2>AI Vision Outputs: Composites, XAI Heatmaps, Segmentation Mask &amp; Bounding Boxes</h2>
        <div className="img-grid">
          <div className="img-box">
            <img src={data.composites?.rgb} alt="Input RGB" />
            <div className="cap">Input RGB</div>
            <div className="subcap">{data.filename}</div>
          </div>
          {data.composites?.false_color && (
            <div className="img-box">
              <img src={data.composites.false_color} alt="False Color" />
              <div className="cap">False Color (NIR-R-G)</div>
              <div className="subcap">Bands B8, B4, B3</div>
            </div>
          )}
          {data.composites?.ndvi && (
            <div className="img-box">
              <img src={data.composites.ndvi} alt="NDVI" />
              <div className="cap">NDVI Map</div>
              <div className="subcap">NDVI = {data.fingerprint?.indices?.NDVI}</div>
            </div>
          )}
          <div className="img-box">
            <img src={data.xai?.gradcam_b64} alt="Grad-CAM" />
            <div className="cap">Grad-CAM XAI</div>
            <div className="subcap">Spatial localization</div>
          </div>
          <div className="img-box">
            <img src={data.xai?.ig_b64} alt="Integrated Gradients" />
            <div className="cap">Integrated Gradients</div>
            <div className="subcap">Axiomatic pixel attribution</div>
          </div>
          <div className="img-box">
            <img src={data.segmentation?.overlay_b64} alt="Segmentation Overlay" />
            <div className="cap">Segmentation Overlay</div>
            <div className="subcap">Sliding-window + OpenCV</div>
          </div>
          <div className="img-box">
            <img src={data.segmentation?.mask_b64} alt="Segmentation Mask" />
            <div className="cap">Segmentation Mask</div>
            <div className="subcap">Per-pixel class map</div>
          </div>
          <div className="img-box">
            <img src={data.detections?.overlay_b64} alt="Bounding Box Detections" />
            <div className="cap">Object Bounding Boxes</div>
            <div className="subcap">{(data.detections?.boxes || []).length} regions detected</div>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2>Top Class Confidence Scores (%)</h2>
          <BarList items={topProbs} maxVal={100} suffix="%" />
          <h2 style={{ marginTop: 14 }}>Band Attribution Share (Integrated Gradients)</h2>
          <BarList items={igItems} maxVal={Math.max(20, ...igItems.map((x) => x.value))} suffix="%" />
        </div>
        <div className="card">
          <h2>Detected Region Bounding Boxes &amp; Segmentation Coverage</h2>
          <table>
            <thead>
              <tr><th>Box</th><th>Label</th><th>Confidence</th><th>[x, y, w, h]</th><th>Area %</th></tr>
            </thead>
            <tbody>
              {(data.detections?.boxes || []).map((b) => (
                <tr key={b.id}>
                  <td>#{b.id}</td>
                  <td>{b.label}</td>
                  <td>{(b.confidence * 100).toFixed(1)}%</td>
                  <td style={{ fontFamily: "var(--mono)" }}>{b.bbox.join(", ")}</td>
                  <td>{b.area_pct}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h2 style={{ marginTop: 14 }}>Segmentation Area Breakdown</h2>
          <div className="chip-row">
            {(data.segmentation?.legend || []).map((item) => (
              <span className="chip" key={item.class_name}>
                <span style={{ display: "inline-block", width: 9, height: 9, borderRadius: 99, background: item.color, marginRight: 6 }} />
                {item.class_name}: {item.area_pct}%
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

function LoginScreen({ onLogin }) {
  const [username, setUsername] = useState("researcher");
  const [password, setPassword] = useState("spectral2026");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try {
      const res = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Login failed");
      onLogin(data);
    } catch (ex) {
      setErr(ex.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login-wrap">
      <form className="login-card" onSubmit={handleSubmit}>
        <h1>🛰️ SpectralAI</h1>
        <p className="muted">Spectral-Spatial Explainable Remote Sensing · EuroSAT-MS &amp; Sentinel-2</p>
        <label className="muted">Username</label>
        <input className="full-input" type="text" value={username} onChange={(e) => setUsername(e.target.value)} required />
        <label className="muted">Password</label>
        <input className="full-input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} required />
        {err && <div className="alert err">{err}</div>}
        <button className="primary" style={{ width: "100%", justifyContent: "center", marginTop: 10 }} disabled={busy}>
          {busy ? "Signing in..." : "Sign in to SpectralAI"}
        </button>
        <div className="alert" style={{ marginTop: 14 }}>
          Default credentials configured in <code>.env</code>: <code>researcher</code> / <code>spectral2026</code>
        </div>
      </form>
    </div>
  );
}

function App() {
  const [authInfo, setAuthInfo] = useState(() => {
    const tok = localStorage.getItem("spectralai_token");
    const user = localStorage.getItem("spectralai_user");
    return tok ? { access_token: tok, username: user || "researcher" } : null;
  });
  const [theme, setTheme] = useState("dark");
  const [tab, setTab] = useState("overview");
  const [overview, setOverview] = useState(null);
  const [datasetStats, setDatasetStats] = useState(null);
  const [xaiBench, setXaiBench] = useState(null);
  const [concepts, setConcepts] = useState(null);
  const [analyses, setAnalyses] = useState([]);

  // Test explorer state
  const [samples, setSamples] = useState([]);
  const [filterClass, setFilterClass] = useState("ALL");
  const [filterCorrect, setFilterCorrect] = useState("all");
  const [xaiArch, setXaiArch] = useState("cnn");
  const [selectedSample, setSelectedSample] = useState(null);
  const [xaiCompare, setXaiCompare] = useState(null);
  const [testVisionResult, setTestVisionResult] = useState(null);
  const [busyMsg, setBusyMsg] = useState("");

  // Live upload state
  const [uploadFile, setUploadFile] = useState(null);
  const [uploadArch, setUploadArch] = useState("cnn");
  const [uploadResult, setUploadResult] = useState(null);
  const [uploadErr, setUploadErr] = useState("");
  const [uploading, setUploading] = useState(false);
  const [sampleFiles, setSampleFiles] = useState([]);

  // Counterfactual state
  const [cfTarget, setCfTarget] = useState("");
  const [cfStrength, setCfStrength] = useState(1.0);
  const [cfResult, setCfResult] = useState(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [tab]);

  useEffect(() => {
    if (!authInfo) return;
    loadInitialData();
  }, [authInfo]);

  async function authFetch(url, opts = {}) {
    const headers = { ...(opts.headers || {}), Authorization: `Bearer ${authInfo.access_token}` };
    const res = await fetch(url, { ...opts, headers });
    if (res.status === 401) {
      handleLogout();
      throw new Error("Session expired. Please sign in again.");
    }
    return res;
  }

  async function loadInitialData() {
    const [ov, ds, xb, cp, an, sf] = await Promise.all([
      fetch("/api/overview").then((r) => r.json()),
      fetch("/api/dataset/stats").then((r) => r.json()),
      fetch("/api/xai-benchmark").then((r) => r.json()),
      fetch("/api/concepts?arch=cnn").then((r) => r.json()),
      fetch("/api/analyses").then((r) => r.json()),
      fetch("/api/sample-files").then((r) => r.json()),
    ]);
    setOverview(ov);
    setDatasetStats(ds);
    setXaiBench(xb);
    setConcepts(cp);
    setAnalyses(an.analyses || []);
    setSampleFiles(sf.files || []);
    await refreshSamples("ALL", "all", "cnn");
  }

  async function refreshSamples(cls = filterClass, corr = filterCorrect, arch = xaiArch) {
    let url = `/api/samples?arch=${encodeURIComponent(arch)}&class_name=${encodeURIComponent(cls)}&limit=24`;
    if (corr !== "all") url += `&correct_only=${corr}`;
    const data = await fetch(url).then((r) => r.json());
    setSamples(data.samples || []);
    if (data.samples && data.samples.length > 0) {
      await inspectSample(data.samples[0].test_index);
    }
  }

  async function inspectSample(idx) {
    const data = await fetch(`/api/sample/${idx}`).then((r) => r.json());
    setSelectedSample(data);
    setXaiCompare(null);
    setTestVisionResult(null);
  }

  async function runMultiXAI() {
    if (!selectedSample) return;
    setBusyMsg("Running Grad-CAM, Integrated Gradients, 13-Band LIME, and GradientSHAP...");
    try {
      const res = await fetch("/api/explain", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ test_index: selectedSample.test_index, arch: xaiArch, include_lime: true, include_shap: true }),
      });
      setXaiCompare(await res.json());
    } finally {
      setBusyMsg("");
    }
  }

  async function runFullTileVision() {
    if (!selectedSample) return;
    setBusyMsg("Running OpenCV segmentation mask + bounding-box detections + XAI...");
    try {
      const res = await authFetch(`/api/analyze-test/${selectedSample.test_index}?arch=${encodeURIComponent(xaiArch)}`, { method: "POST" });
      const data = await res.json();
      setTestVisionResult(data);
      const an = await fetch("/api/analyses").then((r) => r.json());
      setAnalyses(an.analyses || []);
    } finally {
      setBusyMsg("");
    }
  }

  async function runSampleUpload(fileName) {
    setUploading(true);
    setUploadErr("");
    try {
      const fileRes = await fetch(`/api/sample-files/${encodeURIComponent(fileName)}`);
      if (!fileRes.ok) throw new Error("Failed to load sample file");
      const blob = await fileRes.blob();
      const fd = new FormData();
      fd.append("file", new File([blob], fileName));
      const res = await authFetch(`/api/upload?arch=${encodeURIComponent(uploadArch)}`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      setUploadResult(data);
      const an = await fetch("/api/analyses").then((r) => r.json());
      setAnalyses(an.analyses || []);
    } catch (ex) {
      setUploadErr(ex.message);
    } finally {
      setUploading(false);
    }
  }

  async function handleUploadAnalyze(e) {
    e.preventDefault();
    if (!uploadFile) return;
    setUploading(true);
    setUploadErr("");
    try {
      const fd = new FormData();
      fd.append("file", uploadFile);
      const res = await authFetch(`/api/upload?arch=${encodeURIComponent(uploadArch)}`, { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Upload failed");
      setUploadResult(data);
      const an = await fetch("/api/analyses").then((r) => r.json());
      setAnalyses(an.analyses || []);
    } catch (ex) {
      setUploadErr(ex.message);
    } finally {
      setUploading(false);
    }
  }

  async function runCounterfactual() {
    if (!selectedSample) return;
    setBusyMsg("Optimizing domain-constrained counterfactual...");
    try {
      const res = await fetch("/api/counterfactual", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          test_index: selectedSample.test_index,
          arch: "cnn",
          target_class: cfTarget || null,
          intervention_strength: Number(cfStrength),
        }),
      });
      setCfResult(await res.json());
    } finally {
      setBusyMsg("");
    }
  }

  function handleLogin(data) {
    localStorage.setItem("spectralai_token", data.access_token);
    localStorage.setItem("spectralai_user", data.username);
    setAuthInfo(data);
  }

  function handleLogout() {
    localStorage.removeItem("spectralai_token");
    localStorage.removeItem("spectralai_user");
    setAuthInfo(null);
  }

  if (!authInfo) return <LoginScreen onLogin={handleLogin} />;

  const audit = overview?.dataset_audit || {};
  const cnn = overview?.metrics_by_model?.cnn || {};
  const vit = overview?.metrics_by_model?.vit || {};

  return (
    <div>
      <header>
        <div className="brand">
          <span>🛰️ SpectralAI</span>
          <span className="badge">React.js · FastAPI · PyTorch · OpenCV</span>
        </div>
        <nav>
          {[
            ["overview", "Overview & Reports"],
            ["upload", "Live Upload & AI Vision"],
            ["explorer", "Test Explorer & XAI"],
            ["reliability", "Faithfulness & Concepts"],
            ["dataset", "Dataset & History"],
          ].map(([id, label]) => (
            <button key={id} className={tab === id ? "active" : ""} onClick={() => setTab(id)}>{label}</button>
          ))}
        </nav>
        <div className="controls" style={{ marginBottom: 0 }}>
          <span className="muted">User: <strong>{authInfo.username}</strong></span>
          <button className="ghost" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>Theme</button>
          <button className="ghost" onClick={handleLogout}>Sign out</button>
        </div>
      </header>

      <main>
        {tab === "overview" && (
          <div>
            <div className="grid-4">
              <div className="card">
                <div className="stat-label">EuroSAT-MS Dataset</div>
                <div className="stat-val">{audit.total_samples ?? "27,000"}</div>
                <div className="stat-sub">13 Sentinel-2 bands · 10 classes</div>
              </div>
              <div className="card">
                <div className="stat-label">13-Band CNN Test Acc</div>
                <div className="stat-val">{cnn.test_accuracy ? `${(cnn.test_accuracy * 100).toFixed(2)}%` : "—"}</div>
                <div className="stat-sub">Macro-F1: {cnn.macro_f1 ? `${(cnn.macro_f1 * 100).toFixed(2)}%` : "—"}</div>
              </div>
              <div className="card">
                <div className="stat-label">13-Band ViT Test Acc</div>
                <div className="stat-val">{vit.test_accuracy ? `${(vit.test_accuracy * 100).toFixed(2)}%` : "—"}</div>
                <div className="stat-sub">Macro-F1: {vit.macro_f1 ? `${(vit.macro_f1 * 100).toFixed(2)}%` : "—"}</div>
              </div>
              <div className="card">
                <div className="stat-label">Download Project Reports</div>
                <div className="controls" style={{ marginTop: 8, marginBottom: 0 }}>
                  <a className="btn-link" href="/api/reports/download?format=html" target="_blank" rel="noreferrer">HTML</a>
                  <a className="btn-link" href="/api/reports/download?format=md" target="_blank" rel="noreferrer">MD</a>
                  <a className="btn-link" href="/api/reports/download?format=csv" target="_blank" rel="noreferrer">CSV</a>
                  <a className="btn-link" href="/api/reports/download?format=json" target="_blank" rel="noreferrer">JSON</a>
                </div>
              </div>
            </div>

            <div className="card">
              <h2>Model &amp; Modality Comparison (Held-out Test Split)</h2>
              <div style={{ overflowX: "auto" }}>
                <table>
                  <thead>
                    <tr><th>Run</th><th>Model</th><th>Input</th><th>Params</th><th>Train (s)</th><th>Test Accuracy</th><th>Macro-F1</th><th>Weighted-F1</th><th>ECE</th></tr>
                  </thead>
                  <tbody>
                    {(overview?.model_comparison || []).map((r) => (
                      <tr key={r.run_name}>
                        <td>{r.run_name}</td><td>{r.model_name}</td><td>{r.input_mode}</td>
                        <td>{Number(r.params).toLocaleString()}</td><td>{r.train_seconds}</td>
                        <td>{(r.test_accuracy * 100).toFixed(2)}%</td><td>{(r.macro_f1 * 100).toFixed(2)}%</td>
                        <td>{(r.weighted_f1 * 100).toFixed(2)}%</td><td>{r.ece}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h2>CNN Confusion Matrix</h2>
                <img className="plot-img" src="/artifacts/plots/cnn_confusion_matrix.png" alt="CNN Confusion Matrix" />
              </div>
              <div className="card">
                <h2>ViT Confusion Matrix</h2>
                <img className="plot-img" src="/artifacts/plots/vit_confusion_matrix.png" alt="ViT Confusion Matrix" />
              </div>
            </div>
          </div>
        )}

        {tab === "upload" && (
          <div>
            <div className="card">
              <h2>Upload Image for Live AI Analysis (External App &amp; Dashboard)</h2>
              <p className="muted">
                Upload a <strong>13-band Sentinel-2 GeoTIFF (<code>.tif</code>)</strong>, <strong>13-band <code>.npy</code></strong>, or standard <strong>RGB image (<code>.png</code>, <code>.jpg</code>)</strong> from another application. The pipeline returns land-cover predictions, confidence, available spectral bands, OpenCV bounding boxes, segmentation masks, and XAI heatmaps.
              </p>
              <form className="controls" onSubmit={handleUploadAnalyze}>
                <input type="file" accept=".tif,.tiff,.npy,.png,.jpg,.jpeg,.webp,.bmp" onChange={(e) => setUploadFile(e.target.files[0])} required />
                <select value={uploadArch} onChange={(e) => setUploadArch(e.target.value)}>
                  <option value="cnn">13-Band Spectral-Spatial CNN (auto RGB fallback)</option>
                  <option value="vit">13-Band Lightweight ViT (auto RGB fallback)</option>
                </select>
                <button className="primary" type="submit" disabled={uploading}>
                  {uploading ? "Analyzing with PyTorch + OpenCV..." : "Analyze Image Live"}
                </button>
              </form>
              {uploadErr && <div className="alert err">{uploadErr}</div>}
            </div>

            {sampleFiles.length > 0 && (
              <div className="card">
                <h2>Ready-to-Test Sample Images (Download or Test Live)</h2>
                <p className="muted">Held-out Sentinel-2 13-band GeoTIFFs, RGB PNG/JPG patches, and multi-landcover mosaics stored in <code>test_samples/</code>. Download any file or click <strong>Test Live</strong>.</p>
                <div style={{ overflowX: "auto" }}>
                  <table>
                    <thead><tr><th>File</th><th>Format</th><th>Size</th><th>Actions</th></tr></thead>
                    <tbody>
                      {sampleFiles.map((f) => (
                        <tr key={f.name}>
                          <td style={{ fontFamily: "var(--mono)" }}>{f.name}</td>
                          <td>{f.kind}</td>
                          <td>{f.size_kb} KB</td>
                          <td>
                            <div className="controls" style={{ marginBottom: 0 }}>
                              <a className="btn-link" href={f.download_url} download={f.name}>Download</a>
                              <button className="primary" type="button" disabled={uploading} onClick={() => runSampleUpload(f.name)}>
                                Test Live
                              </button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            <AnalysisResultsView data={uploadResult} />

            <div className="card">
              <h2>Connect External Applications via REST API Key</h2>
              <p className="muted">External apps (QGIS, mobile, Python scripts, Postman) can send images to <code>POST http://127.0.0.1:8000/api/v1/analyze</code> using the <code>X-API-Key</code> header configured in <code>.env</code>.</p>
              <pre className="codebox">{`import requests

resp = requests.post(
    "http://127.0.0.1:8000/api/v1/analyze",
    headers={"X-API-Key": "spectralai-dev-key-2026"},
    files={"file": open("sentinel_patch.tif", "rb")},
)
print(resp.json()["predicted_class"], resp.json()["confidence"], resp.json()["detections"]["boxes"])`}</pre>
            </div>
          </div>
        )}

        {tab === "explorer" && (
          <div>
            <div className="card">
              <h2>Held-out EuroSAT-MS Test Gallery</h2>
              <div className="controls">
                <select value={filterClass} onChange={(e) => { setFilterClass(e.target.value); refreshSamples(e.target.value, filterCorrect, xaiArch); }}>
                  <option value="ALL">All 10 Classes</option>
                  {(overview?.classes || []).map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
                <select value={filterCorrect} onChange={(e) => { setFilterCorrect(e.target.value); refreshSamples(filterClass, e.target.value, xaiArch); }}>
                  <option value="all">All Samples</option>
                  <option value="true">Correct Only</option>
                  <option value="false">Misclassified Only</option>
                </select>
                <select value={xaiArch} onChange={(e) => { setXaiArch(e.target.value); refreshSamples(filterClass, filterCorrect, e.target.value); }}>
                  <option value="cnn">Spectral-Spatial CNN</option>
                  <option value="vit">Lightweight Spectral ViT</option>
                </select>
              </div>
              <div className="gallery">
                {samples.map((s) => (
                  <button
                    key={s.test_index}
                    className={`tile-btn ${selectedSample?.test_index === s.test_index ? "selected" : ""}`}
                    onClick={() => inspectSample(s.test_index)}
                    title={`${s.sample_id} · True: ${s.true_class} · Pred: ${s.pred_class}`}
                  >
                    <img src={s.rgb_thumb} alt={s.sample_id} />
                    <div style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{s.true_class}</div>
                    <div style={{ color: s.correct ? "var(--ok)" : "var(--err)", fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {s.correct ? `✓ ${(s.confidence * 100).toFixed(0)}%` : `✗ ${s.pred_class}`}
                    </div>
                  </button>
                ))}
              </div>
            </div>

            {selectedSample && (
              <div className="grid-2">
                <div className="card">
                  <h2>Selected Tile: {selectedSample.sample_id} (True: {selectedSample.true_class})</h2>
                  <div className="img-grid">
                    {[["rgb", "True Color"], ["false_color", "False Color"], ["swir", "SWIR"], ["ndvi", "NDVI"]].map(([k, lbl]) => (
                      <div className="img-box" key={k}>
                        <img src={selectedSample.composites[k]} alt={lbl} />
                        <div className="cap">{lbl}</div>
                      </div>
                    ))}
                  </div>
                  <div className="controls" style={{ marginTop: 12 }}>
                    <button className="primary" onClick={runMultiXAI}>Run 4-Method XAI Comparison</button>
                    <button className="primary" onClick={runFullTileVision}>Run Segmentation &amp; Bounding Boxes</button>
                  </div>
                  {busyMsg && <div className="alert">{busyMsg}</div>}
                </div>
                <div className="card">
                  <h2>13-Band Spectral Signature</h2>
                  <p className="muted">NDVI: {selectedSample.fingerprint?.indices?.NDVI} · NDWI: {selectedSample.fingerprint?.indices?.NDWI} · NDBI: {selectedSample.fingerprint?.indices?.NDBI}</p>
                  <SpectrumSVG
                    bandNames={selectedSample.fingerprint?.band_names}
                    wavelengths={selectedSample.fingerprint?.wavelengths_nm}
                    normMeans={selectedSample.fingerprint?.norm_band_mean}
                    rawMeans={selectedSample.fingerprint?.raw_band_mean}
                  />
                </div>
              </div>
            )}

            {xaiCompare && (
              <div className="card">
                <h2>4-Method XAI Comparison ({xaiCompare.predicted_class}, {(xaiCompare.confidence * 100).toFixed(2)}%)</h2>
                <div className="img-grid">
                  {[["gradcam", "Grad-CAM"], ["integrated_gradients", "Integrated Gradients"], ["lime", "13-Band LIME"], ["shap", "GradientSHAP"]].map(([k, lbl]) => {
                    const m = xaiCompare.methods[k];
                    if (!m) return null;
                    return (
                      <div className="img-box" key={k}>
                        <img src={m.overlay_b64} alt={lbl} />
                        <div className="cap">{lbl}</div>
                        <div className="subcap">Ins: {m.insertion_auc} · Del: {m.deletion_auc}</div>
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            <AnalysisResultsView data={testVisionResult} />
          </div>
        )}

        {tab === "reliability" && (
          <div>
            <div className="card">
              <h2>XAI Faithfulness &amp; Perturbation Stability Benchmark (30 Fixed Samples)</h2>
              <table>
                <thead>
                  <tr><th>Model</th><th>Method</th><th>Insertion AUC (↑)</th><th>Deletion AUC (↓)</th><th>Stability Cosine (↑)</th><th>Stability Spearman (↑)</th><th>ms / img</th></tr>
                </thead>
                <tbody>
                  {Object.values(xaiBench?.benchmarks || {}).flat().map((r, i) => (
                    <tr key={i}>
                      <td>{r.model_name}</td><td>{r.method}</td><td>{r.insertion_auc}</td><td>{r.deletion_auc}</td>
                      <td>{r.stability_cosine}</td><td>{r.stability_spearman}</td><td>{r.ms_per_image}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid-2">
              <div className="card">
                <h2>Live Concept Counterfactual Lab</h2>
                <p className="muted">Target the currently selected tile ({selectedSample?.sample_id || "none"}) and optimize a physically bounded 13-band counterfactual.</p>
                <div className="controls">
                  <select value={cfTarget} onChange={(e) => setCfTarget(e.target.value)}>
                    <option value="">Auto (runner-up class)</option>
                    {(overview?.classes || []).map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                  <input type="range" min="0.4" max="1.5" step="0.1" value={cfStrength} onChange={(e) => setCfStrength(e.target.value)} />
                  <span className="muted">{cfStrength}</span>
                  <button className="primary" onClick={runCounterfactual}>Run Counterfactual</button>
                </div>
                {cfResult && (
                  <div className="alert">
                    <strong>{cfResult.original_class} ({(cfResult.orig_prob * 100).toFixed(1)}%) → {cfResult.counterfactual_class} ({(cfResult.cf_prob * 100).toFixed(1)}%)</strong>
                    <div className="muted">Valid: {String(cfResult.valid)} · Proximity: {cfResult.proximity} · Sparsity: {cfResult.sparsity} · Plausibility: {cfResult.plausibility} · Stability: {cfResult.stability}</div>
                  </div>
                )}
              </div>
              <div className="card">
                <h2>Simulated Domain Shift &amp; Noise Robustness</h2>
                <table>
                  <thead><tr><th>Shift Regime</th><th>CNN Accuracy</th></tr></thead>
                  <tbody>
                    {(xaiBench?.robustness?.cnn?.simulated_domain_shift || []).map((s) => (
                      <tr key={s.shift_regime}><td>{s.shift_regime}</td><td>{(s.accuracy * 100).toFixed(2)}%</td></tr>
                    ))}
                  </tbody>
                </table>
                <div className="alert">{xaiBench?.robustness?.cnn?.limitation_note}</div>
              </div>
            </div>

            <div className="card">
              <h2>Discovered Spectral-Spatial Concept Prototypes (Silhouette: {concepts?.library?.silhouette_score})</h2>
              <div className="grid-3">
                {(concepts?.library?.concepts || []).map((c) => (
                  <div className="card" key={c.concept_id} style={{ marginBottom: 0 }}>
                    <strong>{c.name}: {c.semantic_tag}</strong>
                    <div className="muted">Size: {c.size} · Purity: {(c.purity * 100).toFixed(1)}% · NDVI: {c.mean_ndvi}</div>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 6, marginTop: 8 }}>
                      {(c.prototypes || []).map((p) => (
                        <img key={p.sample_id} src={p.rgb_image} alt={p.sample_id} style={{ width: "100%", borderRadius: 4, imageRendering: "pixelated" }} />
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {tab === "dataset" && (
          <div>
            <div className="grid-2">
              <div className="card">
                <h2>Dataset Management &amp; Cache Files (EuroSAT-MS)</h2>
                <p className="muted">Split: 70% Train (18,900) / 15% Val (4,050) / 15% Test (4,050) · Train-only normalization</p>
                <table>
                  <thead><tr><th>Cache / Manifest File</th><th>Size (MB)</th></tr></thead>
                  <tbody>
                    {(datasetStats?.cache_files || []).map((f) => (
                      <tr key={f.name}><td>{f.name}</td><td>{f.size_mb} MB</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="card">
                <h2>Recent Live Analyses &amp; Reports (SQLite History)</h2>
                <table>
                  <thead><tr><th>ID</th><th>File</th><th>Mode</th><th>Prediction</th><th>Boxes</th><th>Report</th></tr></thead>
                  <tbody>
                    {analyses.map((a) => (
                      <tr key={a.id}>
                        <td>#{a.id}</td><td>{a.filename}</td><td>{a.band_count}-band</td>
                        <td>{a.predicted_class} ({(a.confidence * 100).toFixed(1)}%)</td><td>{a.box_count}</td>
                        <td><a className="btn-link" href={`/api/reports/analysis/${a.id}?format=html`} target="_blank" rel="noreferrer">HTML</a></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <h2>Train-Only 13-Band Sentinel-2 Percentile Normalization Stats</h2>
              <table>
                <thead><tr><th>Band</th><th>p02 (Raw)</th><th>p98 (Raw)</th><th>Mean (Raw)</th><th>Std (Raw)</th></tr></thead>
                <tbody>
                  {(datasetStats?.band_stats?.band_names || []).map((b, i) => (
                    <tr key={b}>
                      <td>{b}</td>
                      <td>{datasetStats.band_stats.p02[i].toFixed(1)}</td>
                      <td>{datasetStats.band_stats.p98[i].toFixed(1)}</td>
                      <td>{datasetStats.band_stats.raw_mean[i].toFixed(1)}</td>
                      <td>{datasetStats.band_stats.raw_std[i].toFixed(1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
