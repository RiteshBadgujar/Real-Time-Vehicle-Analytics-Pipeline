from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
import psycopg
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def create_sample_mp4(path: Path):
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 64),
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    for _ in range(3):
        writer.write(frame)
    writer.release()


def test_stats_returns_expected_aggregations(monkeypatch):
    def fake_fetch(sql, params=()):
        if "COUNT(*) AS total" in sql:
            return [{"total": 5}]
        if "vehicle_type" in sql:
            return [{"vehicle_type": "car", "count": 3}, {"vehicle_type": "bus", "count": 2}]
        if "color" in sql:
            return [{"color": "Blue", "count": 3}, {"color": "Red", "count": 2}]
        if "direction" in sql:
            return [{"direction": "Entry", "count": 3}, {"direction": "Exit", "count": 2}]
        return []

    monkeypatch.setattr(main, "fetch", fake_fetch)

    res = client.get("/api/stats")
    assert res.status_code == 200
    assert res.json() == {
        "total": 5,
        "entry_count": 3,
        "exit_count": 2,
        "by_category": [
            {"vehicle_type": "car", "count": 3},
            {"vehicle_type": "bus", "count": 2},
        ],
        "by_color": [
            {"color": "Blue", "count": 3},
            {"color": "Red", "count": 2},
        ],
        "by_direction": [
            {"direction": "Entry", "count": 3},
            {"direction": "Exit", "count": 2},
        ],
    }


def test_events_returns_vehicle_type_and_validates_limit(monkeypatch):
    sample_time = datetime(2026, 12, 3, 21, 0, 0)

    def fake_fetch(sql, params=()):
        assert "vehicle_type" in sql
        assert params == (5,)
        return [
            {
                "id": 2,
                "vehicle_id": 14,
                "vehicle_type": "car",
                "color": "Blue",
                "direction": "Entry",
                "timestamp": sample_time,
            }
        ]

    monkeypatch.setattr(main, "fetch", fake_fetch)

    res = client.get("/api/events?limit=5")
    assert res.status_code == 200
    data = res.json()
    assert len(data) == 1
    assert data[0]["vehicle_type"] == "car"
    assert data[0]["vehicle_id"] == 14
    assert data[0]["color"] == "Blue"
    assert data[0]["direction"] == "Entry"

    assert client.get("/api/events?limit=0").status_code == 422
    assert client.get("/api/events?limit=101").status_code == 422


def test_missing_database_url_returns_503_safely(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    res = client.get("/api/stats")
    assert res.status_code == 503
    assert res.json() == {"detail": "Database is not configured."}


def test_database_error_hides_credentials(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:super_secret_pw@localhost:5432/vehicle_analytics")

    def fail_connect(*args, **kwargs):
        raise psycopg.OperationalError("connection failed for postgres:super_secret_pw@localhost")

    monkeypatch.setattr(main.psycopg, "connect", fail_connect)

    res = client.get("/api/events")
    assert res.status_code == 503
    assert res.json() == {"detail": "Database is temporarily unavailable."}
    assert "super_secret_pw" not in res.text


def test_upload_valid_mp4_processes_and_cleans_temp_file(monkeypatch, tmp_path):
    sample_video = tmp_path / "sample.mp4"
    create_sample_mp4(sample_video)
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:test@localhost:5432/vehicle_analytics")

    seen_paths = []

    def fake_run_pipeline(source, model_path, database_url, line_position, line_orientation, display, dry_run):
        seen_paths.append(source)
        assert Path(source).exists()
        assert display is False
        assert dry_run is False
        assert line_position == 0.75
        return [
            {"vehicle_id": 7, "vehicle_type": "car", "color": "White", "direction": "Entry"},
            {"vehicle_id": 8, "vehicle_type": "truck", "color": "Black", "direction": "Exit"},
        ]

    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)

    with open(sample_video, "rb") as f:
        res = client.post("/api/upload", files={"file": ("clip.mp4", f, "video/mp4")})

    assert res.status_code == 200
    assert res.json() == {
        "filename": "clip.mp4",
        "total_detected": 2,
        "entry_count": 1,
        "exit_count": 1,
        "events": [
            {"vehicle_id": 7, "vehicle_type": "car", "color": "White", "direction": "Entry"},
            {"vehicle_id": 8, "vehicle_type": "truck", "color": "Black", "direction": "Exit"},
        ],
    }
    assert len(seen_paths) == 1
    assert not Path(seen_paths[0]).exists()


def test_upload_rejects_invalid_extension_and_corrupt_mp4(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:test@localhost:5432/vehicle_analytics")

    res_ext = client.post("/api/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert res_ext.status_code == 400
    assert "mp4" in res_ext.json()["detail"].lower()

    res_empty = client.post("/api/upload", files={"file": ("empty.mp4", b"", "video/mp4")})
    assert res_empty.status_code == 400
    assert "empty" in res_empty.json()["detail"].lower()

    res_bad = client.post("/api/upload", files={"file": ("broken.mp4", b"not a real video", "video/mp4")})
    assert res_bad.status_code == 400
    assert "valid" in res_bad.json()["detail"].lower()


def test_upload_handles_db_error_safely(monkeypatch, tmp_path):
    sample_video = tmp_path / "sample.mp4"
    create_sample_mp4(sample_video)
    monkeypatch.setenv("DATABASE_URL", "postgresql://postgres:secret_pass@localhost:5432/vehicle_analytics")

    def fail_pipeline(**kwargs):
        raise psycopg.OperationalError("connect failed for postgres:secret_pass@localhost")

    monkeypatch.setattr(main, "run_pipeline", fail_pipeline)

    with open(sample_video, "rb") as f:
        res = client.post("/api/upload", files={"file": ("clip.mp4", f, "video/mp4")})

    assert res.status_code == 503
    assert res.json() == {"detail": "Database is temporarily unavailable."}
    assert "secret_pass" not in res.text
