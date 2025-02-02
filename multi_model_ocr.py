from utils.img import ImgPreprocess
from text_detection_module.tesseract import TesseractTextDetect
from ocr_module.trocr import EnglishOCR,SinhalaOCR
from utils.pdf import PdfUtils
from lang_detect_module.lang_detect import EngOrSin
import os
import cv2

def multi_model_ocr_pipeline(pdf_img,languages=[{"lang":"sin","model":"trocr"},{"lang":"en","model":"trocr"}]):

    # Preprocess pdf image
    unwarped_img = ImgPreprocess.unwarp(pdf_img)
    #grayscale
    #binary threshould
    preprocessed_img = unwarped_img
    tesseract_text_detector = TesseractTextDetect()
    sinhala_trocr = SinhalaOCR()
    english_trocr = EnglishOCR()
    # single language detection
    ocr_output = None
    if len(languages) == 1:
        line_bboxes = tesseract_text_detector.detect_lines(preprocessed_img)  # changeback to detect lines
        if languages[0]["lang"] == "sin":
            ocr_output = sinhala_trocr.batch_process(preprocessed_img,line_bboxes)
        if languages[0]["lang"] == "en":
            ocr_output = english_trocr.batch_process(preprocessed_img,line_bboxes)
    
    # bi-lingual
    else:
        word_bboxes = tesseract_text_detector.detect_words(preprocessed_img)
        lang_classified_bboxes = EngOrSin.classify(preprocessed_img,word_bboxes)
        sin_ocr_output = sinhala_trocr.batch_process(preprocessed_img,lang_classified_bboxes["sin"])
        en_ocr_output = english_trocr.batch_process(preprocessed_img,lang_classified_bboxes["en"])
        ocr_output = sin_ocr_output + en_ocr_output       

    return {
        "image" : preprocessed_img,
        "bbox_text" : ocr_output
    }

def create_selectable_pdf(input,languages=[{"lang":"sin","model":"trocr"},{"lang":"en","model":"trocr"}]):
    if (input['mode'] == "img"):
        img_dir = input['img_dir']
        os.listdir(img_dir)
        img_dicts = []
        for file_name in os.listdir(img_dir):
            img_path = os.path.join(img_dir, file_name)
            page_image = cv2.imread(img_path)

            multi_model_result = multi_model_ocr_pipeline(page_image,languages)
            img_dicts.append(multi_model_result)

        pdf_buffer = PdfUtils.create_pdf_with_selectable_text_hocr(img_dicts)

        # pdf_buffer.seek(0)

        # Write to a file on disk
        with open("output.pdf", "wb") as f:
            f.write(pdf_buffer.read())

        pdf_buffer.close() 
    elif (input['mode'] == "pdf"):
        input_pdf_path = input["pdf_path"]

input = {
    "mode" : "img",
    "img_dir" : "./test/one_img"
}

languages=[{"lang":"sin","model":"trocr"}]

create_selectable_pdf(input,languages)

    
    
    