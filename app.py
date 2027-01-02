
import os
import sqlite3
import hashlib
import threading
import gc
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
MAX_DIMENSION = 740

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

                # Keep ONNX Runtime's CPU thread pools and reusable memory
                # buffers small on Render's 512 MB instance.
                import onnxruntime as ort
                from rembg import new_session

                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
                options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
                options.enable_cpu_mem_arena = False
                options.enable_mem_pattern = False

                _session = new_session("u2netp", sess_opts=options)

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


def log_memory(stage):
    """Log current resident memory on Linux without adding a dependency."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("VmRSS:"):
                    print(f"MEMORY {stage}: {line.strip()}")
                    return
    except OSError:
        pass


def process_image(data, client_hash):
    day = today_utc()

    # Prevent simultaneous model inference from multiplying RAM usage.
    with _processing_lock:
        count = get_count(client_hash, day)
        if count >= DAILY_LIMIT:
            raise HTTPException(
                status_code=429,
                detail={
                    "message": "Daily free limit reached. Please come back tomorrow.",
                    "used": count,
                    "limit": DAILY_LIMIT,
                },
            )

        try:
            log_memory("before image decode")
            with Image.open(BytesIO(data)) as check:
                check.verify()

            # Decode, orient and downscale before invoking the AI model.
            with Image.open(BytesIO(data)) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image resolution is too large. Please upload a smaller image.",
                    )

                oriented = ImageOps.exif_transpose(source)
                try:
                    rgb = oriented.convert("RGB")
                    try:
                        rgb.thumbnail(
                            (MAX_DIMENSION, MAX_DIMENSION),
                            Image.Resampling.LANCZOS,
                        )
                        buffer = BytesIO()
                        try:
                            rgb.save(buffer, format="JPEG", quality=88, optimize=True)
                            small_data = buffer.getvalue()
                        finally:
                            buffer.close()
                    finally:
                        rgb.close()
                finally:
                    if oriented is not source:
                        oriented.close()

            # The original upload and decoded image are no longer needed.
            del data
            gc.collect()
            log_memory("after resize, before model")

            print("Starting background removal at max dimension 740px...")
            from rembg import remove

            session = get_session()
            log_memory("after model load, before inference")
            output = remove(small_data, session=session)
            del small_data
            gc.collect()
            log_memory("after inference")
            print("Background removal successful.")

        except HTTPException:
            raise
        except Exception as error:
            print("PROCESSING ERROR:", repr(error))
            raise HTTPException(
                status_code=422,
                detail="Could not process this image. Try another image or a smaller file.",
            )

        # Count only successful removals.
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT count FROM usage WHERE client_id=? AND day=?",
                (client_hash, day),
            ).fetchone()
            current = row[0] if row else 0
            if current >= DAILY_LIMIT:
                raise HTTPException(
                    status_code=429,
                    detail={
                        "message": "Daily free limit reached.",
                        "used": current,
                        "limit": DAILY_LIMIT,
                    },
                )
            conn.execute(
                "INSERT INTO usage(client_id, day, count) VALUES(?,?,1) "
                "ON CONFLICT(client_id, day) DO UPDATE SET count=count+1",
                (client_hash, day),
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
    del data
    gc.collect()

    return Response(
        content=output,
        media_type="image/png",
        headers={
            "Content-Disposition":
            'attachment; filename="premiere-remover.png"'
        }
    )
