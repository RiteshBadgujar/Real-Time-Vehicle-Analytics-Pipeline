# Real-Time Vehicle Analytics Pipeline

A real-time vehicle analytics application using Python, YOLO, ByteTrack, FastAPI, MediaMTX, PostgreSQL, and React.js.

## Project Overview

This project detects and tracks vehicles from traffic videos, classifies vehicle colours, identifies entry and exit movements, and stores detection events in PostgreSQL. A React dashboard displays vehicle analytics.

## Features

- RTSP streaming using MediaMTX.
- Vehicle detection using YOLO.
- Object tracking using ByteTrack.
- Vehicle colour classification.
- Entry and exit detection.
- PostgreSQL data storage.
- FastAPI backend.
- React analytics dashboard.
- MP4 video upload and processing.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| Video Streaming | MediaMTX |
| Video Processing | OpenCV, FFmpeg |
| Detection | YOLO11n |
| Tracking | ByteTrack |
| Backend | FastAPI |
| Database | PostgreSQL |
| Frontend | React.js, Vite |

## Project Structure

```text
Elansol/
├── backend/
│   ├── vehicle_detection.py
│   ├── main.py
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── index.css
│   └── package.json
├── streaming/
│   └── mediamtx/
├── videos/
├── yolo11n.pt
├── .gitignore
└── README.md
```

## Installation

### 1. Clone Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Elansol
```

### 2. Backend Setup

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Environment Configuration

Create `backend/.env`:

```env
DATABASE_URL=postgresql://username:password@localhost:5432/vehicle_analytics
MODEL_PATH=yolo11n.pt
LINE_POSITION=0.75
LINE_ORIENTATION=horizontal
```

### 4. Frontend Setup

```powershell
cd frontend
npm install
```

## Database Setup

Create the PostgreSQL database:

```sql
CREATE DATABASE vehicle_analytics;
```

Connect to `vehicle_analytics` and execute:

```sql
CREATE TABLE vehicle_events (
    id SERIAL PRIMARY KEY,
    vehicle_id INTEGER NOT NULL,
    vehicle_type VARCHAR(30),
    color VARCHAR(50),
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    direction VARCHAR(20)
);
```

## Execution

Run each service in a separate terminal.

### 1. Start MediaMTX

```powershell
cd D:\COding\Elansol\streaming\mediamtx
.\mediamtx.exe
```

### 2. Start RTSP Stream Using FFmpeg

```powershell
ffmpeg -re -stream_loop -1 -i "D:\COding\Elansol\videos\traffic.mp4" -vf "scale=480:-2,fps=10" -an -c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:8554/traffic
```

RTSP URL:

```text
rtsp://127.0.0.1:8554/traffic
```

### 3. Run Vehicle Detection

```powershell
cd D:\COding\Elansol\backend
.\.venv\Scripts\python.exe vehicle_detection.py --source rtsp://127.0.0.1:8554/traffic
```

### 4. Start FastAPI Backend

```powershell
cd D:\COding\Elansol\backend
.\.venv\Scripts\python.exe -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

### 5. Start React Dashboard

```powershell
cd D:\COding\Elansol\frontend
npm.cmd run dev
```

Open:

`http://localhost:5173`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/stats` | Vehicle statistics |
| GET | `/api/events` | Recent vehicle events |
| POST | `/api/upload` | MP4 video upload and processing |

API documentation:

`http://127.0.0.1:8000/docs`

## Database Fields

| Column | Description |
|---|---|
| id | Unique event ID |
| vehicle_id | Vehicle tracking ID |
| vehicle_type | Vehicle category |
| color | Vehicle colour |
| timestamp | Detection timestamp |
| direction | Entry or Exit |

## Project Status

- [x] MediaMTX and RTSP video streaming
- [x] YOLO vehicle detection
- [x] ByteTrack object tracking
- [x] Colour classification
- [x] Line-crossing detection
- [x] PostgreSQL integration
- [x] FastAPI backend
- [x] React dashboard
- [x] MP4 upload and processing

**Note:** The current implementation uses YOLO and ByteTrack. NVIDIA DeepStream integration is not yet completed.

## Author

**Ritesh Badgujar**

GitHub: https://github.com/RiteshBadgujar