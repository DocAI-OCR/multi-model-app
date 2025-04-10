from ocr_module.ocr import OCR
import pytesseract
from concurrent.futures import ThreadPoolExecutor


class Tesseract_OCR (OCR):   

    def process():
        pass 

    def batch_process(self, page_img,bbox_list):
        pass

    def ocr_image(image, lang):
        return pytesseract.image_to_string(image, lang=lang, config='--psm 6')

    def batch_process_cropped_images(self, cropped_images, lang='si', batch_size=100):
        all_decoded_text = []

        with ThreadPoolExecutor() as executor:
            # Submit tasks
            futures = [executor.submit(Tesseract_OCR.ocr_image, img, lang) for img in cropped_images]
            for future in futures:
                all_decoded_text.append(future.result())
        
        return all_decoded_text


