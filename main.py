import os
from typing import Dict
from uuid import uuid4
import requests
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException, Query, Request, Header
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from celery import Celery
from utils.cache import DiskCache
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware
from slowapi.errors import RateLimitExceeded
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()
limiter = Limiter(key_func=get_remote_address)  # limits based on client IP
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"detail": "Rate limit exceeded. Please try again later."},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"], 
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Turnstile secret key
TURNSTILE_SECRET = os.environ.get("TURNSTILE_SECRET")

def verify_turnstile_token(token: str) -> bool:
    response = requests.post(
        "https://challenges.cloudflare.com/turnstile/v0/siteverify",
        data={"secret": TURNSTILE_SECRET, "response": token}
    )
    result = response.json()
    print("Turnstile verification result:", result)
    return result.get("success", False)

# Configure Celery client
RABBITMQ_URL = os.environ.get("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672//")
celery_client = Celery("ocr_tasks", broker=RABBITMQ_URL, backend="rpc://")

active_websockets: Dict[str, WebSocket] = {}

# Track active tasks
active_task_ids =[]

@app.websocket("/ocr-status")
async def websocket_endpoint(
    websocket: WebSocket, 
    task_id: str = Query(...),
    ):
    """
    WebSocket endpoint for real-time task updates.
    """
    if task_id not in active_task_ids:
        await websocket.close(code=1008)  # Policy violation
        return
    
    await websocket.accept()
    active_websockets[task_id] = websocket
    print(f"[WebSocket] Client connected for task_id={task_id}")

    try:
        while True:
            msg = await websocket.receive_text()
            print(f"[WebSocket] Received from client (task_id={task_id}): {msg}")
    except WebSocketDisconnect:
        print(f"[WebSocket] Client disconnected (task_id={task_id})")
        if task_id in active_websockets:
            del active_websockets[task_id]


@app.post("/pdf-to-ocr")
@limiter.limit("5/minute") 
async def ocr_pdf_async(
    request: Request,
    file: UploadFile = File(...), 
    language: str = Query(...),
    cf_turnstile_token: str = Form(...)
):
    if not verify_turnstile_token(cf_turnstile_token):
        raise HTTPException(status_code=403, detail="Turnstile verification failed.")

    pdf_bytes = await file.read()
    task_id = str(uuid4())
    celery_client.send_task("ocr_task", args=[pdf_bytes, task_id,language])
    active_task_ids.append(task_id)
    print(f"[FastAPI] Dispatched Celery task with task_id={task_id}")

    return {"task_id": task_id}


@app.post("/task-done")
# @limiter.limit("10/minute")
async def notify_task_done(
    request: Request,
    task_id: str = Form(...),
    ocr_result: str = Form(...),
    file: UploadFile = File(...),
    ):
    """
    Endpoint for Celery worker to notify when OCR is done.
    """
    if not task_id or not ocr_result:
        raise HTTPException(status_code=400, detail="Missing required parameters")
    
    pdf_bytes = await file.read()
    DiskCache.add_record(task_id,ocr_result,pdf_bytes)
    print(f"[FastAPI] Received OCR result for task_id={task_id}, size={len(pdf_bytes)} bytes")

    # Notify via WebSocket if connected
    websocket = active_websockets.get(task_id)
    if websocket:
        await websocket.send_json({
            "status": "SUCCESS",
            "ocr_result": ocr_result
            })
        print(f"[FastAPI] WebSocket update sent to client (task_id={task_id})")
    else:
        print(f"[FastAPI] No active WebSocket for task_id={task_id}")

    try:
        active_task_ids.remove(task_id)
    except ValueError:
        pass
    return {"detail": "OK"}


@app.get("/ocr-status/{task_id}")
@limiter.limit("20/minute")
def ocr_status(
    request: Request,
    task_id: str,
    cf_turnstile_token: str = Header(...)
    ):
    if not verify_turnstile_token(cf_turnstile_token):
        raise HTTPException(status_code=403, detail="Turnstile verification failed.")
    """
    Polling endpoint to check OCR task status.
    """
    if DiskCache.get_record(task_id):
        return {"status": "SUCCESS"}
    if task_id in active_task_ids:
        return {"status": "PENDING"}
    return  {"status": "EXPIRED"}


@app.get("/ocr-result/{task_id}")
@limiter.limit("5/minute") 
def ocr_result(
    request: Request,
    task_id: str,
    cf_turnstile_token: str = Header(...)
    ):
    """
    Endpoint to download the OCR output PDF.
    """
    if not verify_turnstile_token(cf_turnstile_token):
        raise HTTPException(status_code=403, detail="Turnstile verification failed.")

    result = DiskCache.get_record(task_id)
    if not result:
        raise HTTPException(status_code=404, detail="Result not found")

    pdf_bytes = result["pdf_bytes"]
    temp_path = f"/tmp/{uuid4()}.pdf"
    with open(temp_path, "wb") as f:
        f.write(pdf_bytes)

    return FileResponse(temp_path, media_type="application/pdf", filename="ocr_output.pdf")
