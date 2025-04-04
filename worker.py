import os
import requests
from uuid import uuid4
import tempfile
from celery import Celery
from pipelines.multi_model_ocr_hocr import MultiModelOCR

API_KEY = os.getenv("API_KEY")
# Configure Celery
RABBITMQ_URL = os.environ.get("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672//")
celery_app = Celery("ocr_tasks", broker=RABBITMQ_URL, backend="rpc://")


@celery_app.task(name="ocr_task", bind=True, default_retry_delay=60, max_retries=3)
def ocr_task(self, pdf_bytes: bytes, task_id: str,language: str):
    """
    Celery task to process PDF bytes using MultiModelOCR.
    """
    print(f"[Celery] Starting OCR task for task_id={task_id}")
    languages= language.split('+')
    print("languages at celery",languages)

    try:
        # 1. Save the PDF bytes to a temporary file
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_input_file:
            temp_input_path = temp_input_file.name
            temp_input_file.write(pdf_bytes)
        print(f"[Celery] PDF bytes saved to {temp_input_path}")

        # 2. Run the OCR function
        output_pdf_path, ocr_text = MultiModelOCR.ocr_pdf_file(temp_input_path,languages)
        print(f"[Celery] OCR produced: {output_pdf_path}")

        # 3. Read the output PDF bytes
        with open(output_pdf_path, "rb") as f:
            ocred_bytes = f.read()

        # Optionally clean up temporary files
        os.remove(temp_input_path)
        os.remove(output_pdf_path)

        # 4. Notify FastAPI about task completion
        callback_url = "http://api:8000/task-done"
        headers = {
            "X-API-Key": API_KEY
        }
        data = {
            "task_id": task_id,
            "ocr_result": ocr_text
            }

        files = {
            "file": (
                "ocred.pdf",
                ocred_bytes,
                "application/pdf"
            )
        }

        response = requests.post(callback_url, data=data, files=files, headers=headers, timeout=30)
        response.raise_for_status()
        print(f"[Celery] Successfully notified FastAPI for task_id={task_id}")

    except Exception as e:
        print(f"[Celery] Error in OCR task for task_id={task_id}: {e}")
        self.retry(exc=e)  # Retry the task in case of failure
