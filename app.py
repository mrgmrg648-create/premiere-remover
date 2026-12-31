import os
import sqlite3
import hashlib
from datetime import datetime, timezone
from io import BytesIO

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
from PIL import Image
from rembg import remove, new_session

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "usage.sqlite3")
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "5"))
MAX_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/webp"}

app = FastAPI(title="Premiere Remover API")
# For a public deployment, restrict this to your actual website domain.
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_session = None

def get_session():
    global _session
    if _session is None:
        _session = new_session("u2net")
    return _session

def today_utc():
    return datetime.now(timezone.utc).date().isoformat()

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS usage (
                client_id TEXT NOT NULL,
                day TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (client_id, day)
            )
        """)
init_db()

def valid_client_id(raw: str) -> str:
    if not raw or len(raw) < 8 or len(raw) > 160:
        raise HTTPException(status_code=400, detail="Missing or invalid client ID.")
    # Store a hash, not the raw browser identifier.
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def get_count(client_hash: str, day: str) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT count FROM usage WHERE client_id=? AND day=?",
            (client_hash, day)
        ).fetchone()
    return row[0] if row else 0

@app.get("/")
def home():
    return {"service": "Premiere Remover API", "status": "online", "daily_free_limit": DAILY_LIMIT}

@app.get("/usage")
def usage(x_client_id: str = Header(default="")):
    client_hash = valid_client_id(x_client_id)
    count = get_count(client_hash, today_utc())
    return {"used": count, "limit": DAILY_LIMIT, "remaining": max(0, DAILY_LIMIT-count), "reset": "UTC midnight"}

@app.post("/remove")
async def remove_background(file: UploadFile = File(...), x_client_id: str = Header(default="")):
    client_hash = valid_client_id(x_client_id)
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Please upload a PNG, JPG, or WEBP image.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
    day = today_utc()

    # Check quota before expensive AI inference.
    count = get_count(client_hash, day)
    if count >= DAILY_LIMIT:
        raise HTTPException(status_code=429, detail={
            "message": f"Daily free limit reached. You can remove up to {DAILY_LIMIT} images per day. Your limit resets at UTC midnight.",
            "used": count, "limit": DAILY_LIMIT
        })

    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        output = remove(data, session=get_session())
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=422, detail="Could not process this image. Try another image or a smaller file.")

    # Count only successful processing. A single SQLite transaction avoids basic race conditions.
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT count FROM usage WHERE client_id=? AND day=?",
            (client_hash, day)
        ).fetchone()
        current = row[0] if row else 0
        if current >= DAILY_LIMIT:
            raise HTTPException(status_code=429, detail={
                "message": f"Daily free limit reached ({DAILY_LIMIT} removals per day). Please come back tomorrow.",
                "used": current, "limit": DAILY_LIMIT
            })
        conn.execute(
            "INSERT INTO usage(client_id, day, count) VALUES(?,?,1) "
            "ON CONFLICT(client_id, day) DO UPDATE SET count=count+1",
            (client_hash, day)
        )

    return Response(
        content=output,
        media_type="image/png",
        headers={"Content-Disposition": 'attachment; filename="premiere-remover.png"'}
    )
