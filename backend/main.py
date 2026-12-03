import os
import tempfile
from pathlib import Path
import cv2
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

try:
    from vehicle_detection import run_pipeline
except ImportError:
    from backend.vehicle_detection import run_pipeline

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
load_dotenv(BASE_DIR / ".env")
load_dotenv(ROOT_DIR / ".env")

MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
CHUNK_SIZE = 1024 * 1024  # 1 MB

app = FastAPI(title="Vehicle Analytics API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def resolve_model_path():
    raw_path = os.getenv("MODEL_PATH", "yolo11n.pt")
    candidate = Path(raw_path)
    if candidate.is_file():
        return str(candidate)
    root_candidate = ROOT_DIR / raw_path
    if root_candidate.is_file():
        return str(root_candidate)
    return raw_path


def fetch(sql, params=()):
    """Run a read-only SELECT query and return rows as dicts without exposing DB credentials."""
    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise HTTPException(status_code=503, detail="Database is not configured.")

    try:
        with psycopg.connect(db_url, row_factory=dict_row) as conn:
            return conn.execute(sql, params).fetchall()
    except psycopg.Error:
        raise HTTPException(status_code=503, detail="Database is temporarily unavailable.")


def is_valid_mp4_video(file_path):
    cap = cv2.VideoCapture(file_path)
    try:
        if not cap.isOpened():
            return False
        ret, _ = cap.read()
        return bool(ret)
    finally:
        cap.release()


@app.get("/api/stats")
def stats():
    total_rows = fetch("SELECT COUNT(*) AS total FROM vehicle_events")
    total = total_rows[0]["total"] if total_rows else 0

    by_category = fetch(
        "SELECT COALESCE(NULLIF(vehicle_type, ''), 'Unknown') AS vehicle_type, "
        "COUNT(*) AS count FROM vehicle_events GROUP BY 1 ORDER BY count DESC"
    )
    by_color = fetch(
        "SELECT COALESCE(NULLIF(color, ''), 'Unknown') AS color, "
        "COUNT(*) AS count FROM vehicle_events GROUP BY 1 ORDER BY count DESC"
    )
    by_direction = fetch(
        "SELECT COALESCE(NULLIF(direction, ''), 'Unknown') AS direction, "
        "COUNT(*) AS count FROM vehicle_events GROUP BY 1 ORDER BY count DESC"
    )

    entry_count = sum(r["count"] for r in by_direction if r["direction"].lower() == "entry")
    exit_count = sum(r["count"] for r in by_direction if r["direction"].lower() == "exit")

    return {
        "total": total,
        "entry_count": entry_count,
        "exit_count": exit_count,
        "by_category": by_category,
        "by_color": by_color,
        "by_direction": by_direction,
    }


@app.get("/api/events")
def events(limit: int = Query(20, ge=1, le=100)):
    return fetch(
        'SELECT id, vehicle_id, vehicle_type, color, direction, "timestamp" '
        'FROM vehicle_events ORDER BY "timestamp" DESC, id DESC LIMIT %s',
        (limit,),
    )


@app.post("/api/upload")
def upload_video(
    file: UploadFile = File(...),
    line_position: float | None = Form(default=None),
    line_orientation: str | None = Form(default=None),
):
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 video files are supported.")

    pos = line_position if line_position is not None else float(os.getenv("LINE_POSITION", "0.75"))
    orient = line_orientation or os.getenv("LINE_ORIENTATION", "horizontal")
    if not 0.0 < pos < 1.0:
        raise HTTPException(status_code=400, detail="line_position must be between 0 and 1.")
    if orient not in ("horizontal", "vertical"):
        raise HTTPException(status_code=400, detail="line_orientation must be 'horizontal' or 'vertical'.")

    db_url = os.getenv("DATABASE_URL")
    if not db_url:
        raise HTTPException(status_code=503, detail="Database is not configured.")

    tmp_path = None
    try:
        total_bytes = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
            tmp_path = tmp_file.name
            while True:
                chunk = file.file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="File exceeds 200 MB upload limit.")
                tmp_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        if not is_valid_mp4_video(tmp_path):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid readable MP4 video.")

        detected_events = run_pipeline(
            source=tmp_path,
            model_path=resolve_model_path(),
            database_url=db_url,
            line_position=pos,
            line_orientation=orient,
            display=False,
            dry_run=False,
        )
    except HTTPException:
        raise
    except psycopg.Error:
        raise HTTPException(status_code=503, detail="Database is temporarily unavailable.")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video processing failed: {type(exc).__name__}")
    finally:
        file.file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    entry_count = sum(1 for ev in detected_events if ev["direction"] == "Entry")
    exit_count = sum(1 for ev in detected_events if ev["direction"] == "Exit")

    return {
        "filename": filename,
        "total_detected": len(detected_events),
        "entry_count": entry_count,
        "exit_count": exit_count,
        "events": detected_events,
    }
