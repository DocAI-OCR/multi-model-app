from ocr_module.ocr import OCR
import pytesseract
from pytesseract import Output

class Tesseract_OCR (OCR):   

    def process():
        pass 

    def batch_process(self, page_img,bbox_list):
        pass


    def batch_process_cropped_images(self, cropped_images, lang='si', batch_size=100):
        # Tesseract language configuration
        tesseract_lang = 'sin+eng' if lang == 'si' else 'eng+sin'  # Assuming 'sin' for Sinhala and 'eng' for English in Tesseract
        all_decoded_text = []

        i = 0
        # Process images in batches
        for batch_start in range(0, len(cropped_images), batch_size):
            print(lang, "batch", i, "start", batch_start, "of", len(cropped_images))
            i += 1
            
            # Slice the batch
            batch_images = cropped_images[batch_start:batch_start + batch_size]

            # Perform OCR for each image in the batch
            batch_decoded_texts = [
                pytesseract.image_to_string(image, lang=tesseract_lang, config='--psm 6') for image in batch_images
            ]
            
            # Collect decoded texts
            all_decoded_text.extend(batch_decoded_texts)
        
        return all_decoded_text


