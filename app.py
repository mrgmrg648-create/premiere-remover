
import os
import sqlite3
import hashlib
import threading
from datetime import datetime, timezone
from io import BytesIO

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
from PIL import Image, ImageOps
from starlette.concurrency import run_in_threadpool

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "usage.sqlite3")

DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "5"))
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 12_000_000
MAX_DIMENSION = 1024

ALLOWED_TYPES = {
    "image/png",
    "image/jpeg",
    "image/webp"
}

app = FastAPI(title="Premiere Remover API")

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# AI is NOT loaded when the website starts.
_session = None
_model_lock = threading.Lock()
_processing_lock = threading.Lock()


def get_session():
    global _session

    if _session is None:
        with _model_lock:
            if _session is None:
                print("Loading lightweight AI model...")

                from rembg import new_session

                _session = new_session("u2netp")

                print("AI model loaded successfully.")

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


def valid_client_id(raw):
    if not raw or len(raw) < 8 or len(raw) > 160:
        raise HTTPException(
            status_code=400,
            detail="Missing or invalid client ID."
        )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def get_count(client_hash, day):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT count FROM usage WHERE client_id=? AND day=?",
            (client_hash, day)
        ).fetchone()

    return row[0] if row else 0


@app.get("/")
def home():
    return FileResponse(
        os.path.join(APP_DIR, "index.html")
    )


@app.get("/usage")
def usage(x_client_id: str = Header(default="")):
    client_hash = valid_client_id(x_client_id)
    count = get_count(client_hash, today_utc())

    return {
        "used": count,
        "limit": DAILY_LIMIT,
        "remaining": max(0, DAILY_LIMIT - count),
        "reset": "UTC midnight"
    }


def process_image(data, client_hash):
    day = today_utc()

    # Prevent multiple AI jobs from consuming RAM simultaneously.
    with _processing_lock:

        count = get_count(client_hash, day)

        if count >= DAILY_LIMIT:
            raise HTTPException(
                status_code=429,
                detail={
                    "message": "Daily free limit reached. "
                    "Please come back tomorrow.",
                    "used": count,
                    "limit": DAILY_LIMIT
                }
            )

        try:
            # Verify image before decoding it.
            with Image.open(BytesIO(data)) as check:
                check.verify()

            # Open and resize image to reduce AI memory use.
            with Image.open(BytesIO(data)) as image:

                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image resolution is too large. "
                               "Please upload a smaller image."
                    )

                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")

                image.thumbnail(
                    (MAX_DIMENSION, MAX_DIMENSION),
                    Image.Resampling.LANCZOS
                )

                buffer = BytesIO()
                image.save(buffer, format="JPEG", quality=90)

                small_data = buffer.getvalue()
                buffer.close()

            print("Starting background removal...")

            # Import AI only when actually processing an image.
            from rembg import remove

            output = remove(
                small_data,
                session=get_session()
            )

            del small_data

            print("Background removal successful.")

        except HTTPException:
            raise

        except Exception as error:
            print("PROCESSING ERROR:", repr(error))

            raise HTTPException(
                status_code=422,
                detail="Could not process this image. "
                       "Try another image or a smaller file."
            )

        # Count only successful removals.
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("BEGIN IMMEDIATE")

            row = conn.execute(
                "SELECT count FROM usage "
                "WHERE client_id=? AND day=?",
                (client_hash, day)
            ).fetchone()

            current = row[0] if row else 0

            if current >= DAILY_LIMIT:
                raise HTTPException(
                    status_code=429,
                    detail={
                        "message": "Daily free limit reached.",
                        "used": current,
                        "limit": DAILY_LIMIT
                    }
                )

            conn.execute(
                "INSERT INTO usage(client_id, day, count) "
                "VALUES(?,?,1) "
                "ON CONFLICT(client_id, day) "
                "DO UPDATE SET count=count+1",
                (client_hash, day)
            )

        return output


@app.post("/remove")
async def remove_background(
    file: UploadFile = File(...),
    x_client_id: str = Header(default="")
):
    client_hash = valid_client_id(x_client_id)

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Please upload a PNG, JPG, or WEBP image."
        )

    data = await file.read(MAX_BYTES + 1)

    if not data:
        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty."
        )

    if len(data) > MAX_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image must be 10 MB or smaller."
        )

    output = await run_in_threadpool(
        process_image,
        data,
        client_hash
    )

    return Response(
        content=output,
        media_type="image/png",
        headers={
            "Content-Disposition":
            'attachment; filename="premiere-remover.png"'
        }
    )
