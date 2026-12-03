import { useEffect, useRef, useState } from "react";
import "./App.css";

const API_BASE = "http://localhost:8000/api";
const MAX_FILE_BYTES = 200 * 1024 * 1024;

const COLOR_SWATCHES = {
  red: "#dc2626",
  white: "#ffffff",
  black: "#111827",
  blue: "#2563eb",
  silver: "#cbd5e1",
  grey: "#64748b",
  other: "#94a3b8",
  unknown: "#e2e8f0",
};

const INITIAL_STATS = {
  total: 0,
  entry_count: 0,
  exit_count: 0,
  by_category: [],
  by_color: [],
};

function validateMp4File(file) {
  if (!file) return "Please select an MP4 video file.";
  if (!file.name.toLowerCase().endsWith(".mp4")) {
    return "Invalid file format. Only .mp4 files are allowed.";
  }
  if (file.type && file.type !== "video/mp4") {
    return "Invalid MIME type. Please upload an MP4 video.";
  }
  if (file.size === 0) {
    return "The selected MP4 file is empty.";
  }
  if (file.size > MAX_FILE_BYTES) {
    return "File exceeds the 200 MB size limit.";
  }
  return "";
}

export default function App() {
  const [stats, setStats] = useState(INITIAL_STATS);
  const [events, setEvents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastUpdated, setLastUpdated] = useState("");

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadStatus, setUploadStatus] = useState("idle");
  const [uploadResult, setUploadResult] = useState(null);
  const [refreshTick, setRefreshTick] = useState(0);
  const fileInputRef = useRef(null);

  useEffect(() => {
    let active = true;

    const fetchJson = async (path) => {
      const res = await fetch(`${API_BASE}${path}`);
      if (!res.ok) {
        let message = `API error (${res.status})`;
        try {
          const body = await res.json();
          if (body.detail) message = body.detail;
        } catch {
          // Ignore non-JSON error bodies
        }
        throw new Error(message);
      }
      return res.json();
    };

    const loadData = async () => {
      try {
        const [statsData, eventsData] = await Promise.all([
          fetchJson("/stats"),
          fetchJson("/events?limit=20"),
        ]);
        if (!active) return;
        setStats(statsData);
        setEvents(eventsData);
        setError("");
        setLastUpdated(new Date().toLocaleTimeString());
      } catch (err) {
        if (!active) return;
        setError(err.message || "Unable to connect to backend API.");
      } finally {
        if (active) setLoading(false);
      }
    };

    loadData();
    const timer = setInterval(loadData, 2000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [refreshTick]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelect = (file) => {
    const validationError = validateMp4File(file);
    if (validationError) {
      setUploadError(validationError);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setUploadError("");
    setUploadResult(null);
    setUploadProgress(0);
    setUploadStatus("idle");
  };

  const handleClearFile = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl("");
    setUploadError("");
    setUploadProgress(0);
    setUploadStatus("idle");
    setUploadResult(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    if (uploadStatus === "uploading" || uploadStatus === "processing") return;
    const dropped = event.dataTransfer.files?.[0];
    if (dropped) handleFileSelect(dropped);
  };

  const handleUpload = () => {
    const validationError = validateMp4File(selectedFile);
    if (validationError) {
      setUploadError(validationError);
      return;
    }

    setUploadError("");
    setUploadResult(null);
    setUploadProgress(0);
    setUploadStatus("uploading");

    const formData = new FormData();
    formData.append("file", selectedFile);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API_BASE}/upload`);

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        const pct = Math.round((event.loaded / event.total) * 100);
        setUploadProgress(pct);
        if (pct === 100) setUploadStatus("processing");
      }
    };

    xhr.onload = () => {
      let body = null;
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        // Ignore non-JSON error bodies
      }

      if (xhr.status >= 200 && xhr.status < 300 && body) {
        setUploadProgress(100);
        setUploadStatus("done");
        setUploadResult(body);
        setRefreshTick((t) => t + 1);
      } else {
        setUploadStatus("idle");
        setUploadError(body?.detail || `Upload failed (${xhr.status}).`);
      }
    };

    xhr.onerror = () => {
      setUploadStatus("idle");
      setUploadError("Network error while uploading video.");
    };

    xhr.send(formData);
  };

  const isBusy = uploadStatus === "uploading" || uploadStatus === "processing";
  const statusClass = error ? "error" : loading ? "" : "live";
  const statusText = error
    ? "API Disconnected"
    : loading
      ? "Loading..."
      : `Live${lastUpdated ? ` • ${lastUpdated}` : ""}`;

  return (
    <main className="dashboard">
      <header className="dashboard-header">
        <div>
          <h1>Vehicle Analytics Dashboard</h1>
          <p className="subtitle">
            Real-time RTSP &amp; MP4 vehicle detection, tracking, colour classification, and line crossings
          </p>
        </div>
        <span className={`status-badge ${statusClass}`}>{statusText}</span>
      </header>

      {error && (
        <div className="alert-error" role="alert">
          <strong>Connection Error:</strong> {error}
        </div>
      )}

      <section className="card" aria-label="MP4 video upload">
        <div className="card-header">
          <h2>Upload MP4 Video</h2>
          <span className="card-hint">Max 200 MB • Processed with YOLO11n + ByteTrack</span>
        </div>

        <div className="upload-layout">
          <div>
            <div
              className={`dropzone ${isDragging ? "dragging" : ""} ${isBusy ? "disabled" : ""}`}
              onClick={() => !isBusy && fileInputRef.current?.click()}
              onDragOver={(e) => {
                e.preventDefault();
                if (!isBusy) setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if ((e.key === "Enter" || e.key === " ") && !isBusy) {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
            >
              <p className="dropzone-title">Drag &amp; drop an MP4 file here, or click to browse</p>
              <p className="dropzone-sub">Vehicles crossing the counting line will be saved to PostgreSQL</p>
              <input
                ref={fileInputRef}
                className="hidden-input"
                type="file"
                accept=".mp4,video/mp4"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleFileSelect(file);
                }}
              />
            </div>

            <div className="upload-actions">
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleUpload}
                disabled={!selectedFile || isBusy}
              >
                {uploadStatus === "uploading"
                  ? "Uploading..."
                  : uploadStatus === "processing"
                    ? "Processing Video..."
                    : "Upload & Analyze"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={handleClearFile}
                disabled={!selectedFile || isBusy}
              >
                Clear
              </button>
            </div>

            {(isBusy || uploadStatus === "done") && (
              <div className="progress-box">
                <div className="progress-header">
                  <span>
                    {uploadStatus === "uploading"
                      ? "Uploading MP4..."
                      : uploadStatus === "processing"
                        ? "Detecting & tracking vehicles..."
                        : "Analysis complete"}
                  </span>
                  <span>{uploadProgress}%</span>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${uploadProgress}%` }} />
                </div>
              </div>
            )}

            {uploadError && (
              <div className="alert-error" role="alert" style={{ marginTop: 12 }}>
                {uploadError}
              </div>
            )}
          </div>

          <div className="preview-box">
            {previewUrl && selectedFile ? (
              <>
                <div className="preview-meta">
                  <strong>{selectedFile.name}</strong>
                  <span>{(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</span>
                </div>
                <video className="preview-video" controls src={previewUrl} />
              </>
            ) : (
              <p className="empty-text">Select an MP4 file to preview it before running detection.</p>
            )}
          </div>
        </div>

        {uploadResult && (
          <div className="upload-result">
            <h3>Processing Results — {uploadResult.filename}</h3>
            <div className="result-pills">
              <span className="result-pill">Crossings Detected: {uploadResult.total_detected}</span>
              <span className="result-pill">Entry: {uploadResult.entry_count}</span>
              <span className="result-pill">Exit: {uploadResult.exit_count}</span>
            </div>

            {uploadResult.events.length === 0 ? (
              <p className="empty-text">No vehicles crossed the counting line in this video.</p>
            ) : (
              <div className="table-wrapper">
                <table className="events-table">
                  <thead>
                    <tr>
                      <th>Vehicle ID</th>
                      <th>Type</th>
                      <th>Colour</th>
                      <th>Direction</th>
                    </tr>
                  </thead>
                  <tbody>
                    {uploadResult.events.map((ev) => (
                      <tr key={`${ev.vehicle_id}-${ev.direction}`}>
                        <td>#{ev.vehicle_id}</td>
                        <td style={{ textTransform: "capitalize" }}>{ev.vehicle_type}</td>
                        <td>{ev.color}</td>
                        <td>
                          <span className={`direction-tag ${ev.direction.toLowerCase()}`}>
                            {ev.direction}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      {loading ? (
        <div className="loading-box">Loading vehicle analytics...</div>
      ) : (
        <>
          <section className="summary-grid" aria-label="Summary counts">
            <div className="card">
              <p className="stat-label">Total Vehicles</p>
              <p className="stat-value">{stats.total}</p>
            </div>
            <div className="card">
              <p className="stat-label">Entry Count</p>
              <p className="stat-value entry">{stats.entry_count}</p>
            </div>
            <div className="card">
              <p className="stat-label">Exit Count</p>
              <p className="stat-value exit">{stats.exit_count}</p>
            </div>
          </section>

          <section className="breakdown-grid" aria-label="Breakdowns">
            <div className="card">
              <h2>Vehicle Categories</h2>
              {stats.by_category.length === 0 ? (
                <p className="empty-text">No vehicle categories recorded yet.</p>
              ) : (
                <ul className="breakdown-list">
                  {stats.by_category.map((item) => (
                    <li className="breakdown-item" key={item.vehicle_type}>
                      <span className="item-label">{item.vehicle_type}</span>
                      <span className="count-pill">{item.count}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="card">
              <h2>Colour Breakdown</h2>
              {stats.by_color.length === 0 ? (
                <p className="empty-text">No vehicle colours recorded yet.</p>
              ) : (
                <ul className="breakdown-list">
                  {stats.by_color.map((item) => {
                    const swatch = COLOR_SWATCHES[item.color.toLowerCase()] || "#94a3b8";
                    return (
                      <li className="breakdown-item" key={item.color}>
                        <span className="item-label">
                          <span className="color-dot" style={{ backgroundColor: swatch }} />
                          {item.color}
                        </span>
                        <span className="count-pill">{item.count}</span>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          </section>

          <section className="card" aria-label="Recent events">
            <h2>Recent Events</h2>
            {events.length === 0 ? (
              <p className="empty-text">No vehicle events recorded yet.</p>
            ) : (
              <div className="table-wrapper">
                <table className="events-table">
                  <thead>
                    <tr>
                      <th>Vehicle ID</th>
                      <th>Type</th>
                      <th>Colour</th>
                      <th>Direction</th>
                      <th>Timestamp</th>
                    </tr>
                  </thead>
                  <tbody>
                    {events.map((event) => {
                      const dir = event.direction || "Unknown";
                      const dirClass = dir.toLowerCase();
                      return (
                        <tr key={event.id}>
                          <td>#{event.vehicle_id}</td>
                          <td style={{ textTransform: "capitalize" }}>
                            {event.vehicle_type || "Unknown"}
                          </td>
                          <td>{event.color || "Unknown"}</td>
                          <td>
                            <span className={`direction-tag ${dirClass}`}>{dir}</span>
                          </td>
                          <td>{new Date(event.timestamp).toLocaleString()}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </main>
  );
}
