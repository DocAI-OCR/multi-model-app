import os
from typing import Dict
from uuid import uuid4
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from celery import Celery

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Replace with specific origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],  # Allow custom headers like X-API-KEY
)

# Configure Celery client
RABBITMQ_URL = os.environ.get("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672//")
celery_client = Celery("ocr_tasks", broker=RABBITMQ_URL, backend="rpc://")

# Track active WebSockets and in-memory OCR results
active_websockets: Dict[str, WebSocket] = {}
ocr_files: Dict[str, bytes] = {}
ocr_results: Dict[str,str] = {}


@app.websocket("/ocr-status")
async def websocket_endpoint(websocket: WebSocket, task_id: str):
    """
    WebSocket endpoint for real-time task updates.
    """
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
async def ocr_pdf_async(file: UploadFile = File(...), language: str = Query(...)):
    """
    Endpoint to upload PDF and trigger OCR asynchronously.
    """
    print("languages at fastapi",language)
    pdf_bytes = await file.read()
    task_id = str(uuid4())

    # Dispatch Celery task using send_task
    celery_client.send_task("ocr_task", args=[pdf_bytes, task_id,language])
    print(f"[FastAPI] Dispatched Celery task with task_id={task_id}")

    return {"task_id": task_id}


@app.post("/task-done")
async def notify_task_done(
    task_id: str = Form(...),
    ocr_result: str = Form(...),
    file: UploadFile = File(...)
):
    """
    Endpoint for Celery worker to notify when OCR is done.
    """
    if not task_id or not ocr_result:
        raise HTTPException(status_code=400, detail="Missing required parameters")
    
    pdf_bytes = await file.read()
    ocr_files[task_id] = pdf_bytes
    # ocr_results[task_id] = ocr_result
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

    return {"detail": "OK"}


@app.get("/ocr-status/{task_id}")
def ocr_status(task_id: str):
    """
    Polling endpoint to check OCR task status.
    """
    if task_id in ocr_files:
        return {"status": "SUCCESS"}
    return {"status": "PENDING"}


@app.get("/ocr-result/{task_id}")
def ocr_result(task_id: str):
    """
    Endpoint to download the OCR output PDF.
    """
    if task_id not in ocr_files:
        raise HTTPException(status_code=404, detail="Result not found")

    pdf_bytes = ocr_files[task_id]
    temp_path = f"/tmp/{uuid4()}.pdf"
    with open(temp_path, "wb") as f:
        f.write(pdf_bytes)

    return FileResponse(temp_path, media_type="application/pdf", filename="ocr_output.pdf")
