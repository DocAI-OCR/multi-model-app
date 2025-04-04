from .trocr import TrOCR
from .tesseract import Tesseract_OCR
class OCRFactory:
    @staticmethod
    def get_model(lang, model_type):
        if lang == "sin":
            if model_type == "trocr":
                return TrOCR()  # Assuming you have defined TrOCR class elsewhere
            elif model_type == "tesseract":
                return Tesseract_OCR()  # Assuming you have defined Tesseract_OCR class elsewhere
            else:
                raise ValueError(f"Not supported model: {model_type}")
        elif lang == "eng":
            if model_type == "trocr":
                return TrOCR()
            elif model_type == "tesseract":
                return Tesseract_OCR()
            else:
                raise ValueError(f"Not supported model: {model_type}")
        else:
            raise ValueError(f"Unsupported language: {lang}")