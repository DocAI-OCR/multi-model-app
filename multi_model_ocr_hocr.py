from utils.img import ImgPreprocess
from text_detection_module.tesseract import TesseractTextDetect
from ocr_module.trocr import TrOCR
from utils.pdf import PdfUtils
from lang_detect_module.lang_detect import EngOrSin
from lang_detect_module.classifier import TextLanguageClassifier
import os
import cv2
from PIL import Image
import pandas as pd
import numpy as np

class MultiModelOCR:
    def single_page_pipeline(pdf_img,languages=[{"lang":"sin","model":"trocr"},{"lang":"en","model":"trocr"}]):
        
        tesseract_text_detector = TesseractTextDetect()
        trocr = TrOCR()

        # Preprocess pdf image
        unwarped_img = ImgPreprocess.unwarp(pdf_img)
        #binary threshould
        # grayscale_image = cv2.cvtColor(unwarped_img, cv2.COLOR_BGR2GRAY)
        preprocessed_img = unwarped_img
        preprocessed_img_pil =  Image.fromarray(preprocessed_img)
        
        df = tesseract_text_detector.detect_hierarchy(preprocessed_img)
        if 'text' not in df.columns:
            df['text'] = ""

        all_word_indices = []
        all_word_images = []
        for idx, row in df.iterrows():
            if row['level'] != 5:
                continue  # Process only word-level entries
            # Extract the bounding box coordinates
            left   = int(row['left'])
            top    = int(row['top'])
            width  = int(row['width'])
            height = int(row['height'])
            right  = left + width
            bottom = top + height
            
            # Crop the word image
            word_img = preprocessed_img_pil.crop((left, top, right, bottom))
            
            all_word_indices.append(idx)
            all_word_images.append(word_img)

        # Group the indices and images based on detected language.
        english_indices = []
        english_images = []
        sinhala_indices = []
        sinhala_images = []

        if(len(languages)==1):
            if languages[0]['lang'] == "sin":
                sinhala_indices = all_word_indices
                sinhala_images = all_word_images
            if languages[0]['lang'] == "en":
                english_indices = all_word_indices
                english_images = all_word_images
            else:
                raise ValueError(f"Unexpected language {lang}")
        else:

            predicted_languages = EngOrSin.batch_detect_language(all_word_images)
            # print("predicted_languages",predicted_languages)

            for i, lang in enumerate(predicted_languages):
                if lang == "en":
                    english_indices.append(all_word_indices[i])
                    english_images.append(all_word_images[i])
                elif lang == "si":
                    sinhala_indices.append(all_word_indices[i])
                    sinhala_images.append(all_word_images[i])
                    # sinhala_images.append(cv2.cvtColor(np.array(all_word_images[i]), cv2.COLOR_RGB2BGR))
                else:
                    raise ValueError (f"Invalid value for language {lang}")

        # Update the DataFrame with the recognized text
        # Process the English group.
        if english_images:
            english_texts = trocr.batch_process_cropped_images(cropped_images=english_images,lang='en')
            print("english_texts",english_texts)
            for idx, text in zip(english_indices, english_texts):
                df.at[idx, 'text'] = text

        # Process the Sinhala group.
        if sinhala_images:
            sinhala_texts = trocr.batch_process_cropped_images(cropped_images=english_images,lang='si')
            print("sinhala_texts",sinhala_texts)
            for idx, text in zip(sinhala_indices, sinhala_texts):
                df.at[idx, 'text'] = text

        return df,preprocessed_img


    def multi_page_pipeline(page_images,languages=[{"lang":"sin","model":"trocr"},{"lang":"en","model":"trocr"}],output_type='df'):
        whole_ocr_df = None
        preprocessed_page_images = []

        for img_num,page_image in enumerate(page_images):
            page_ocr_df,preprocessed_page_image = MultiModelOCR.single_page_pipeline(pdf_img=page_image,languages=languages)

            page_ocr_df['whole_ocr_df'] = img_num + 1
            if whole_ocr_df is None:
                whole_ocr_df = page_ocr_df
            else:
                pd.concat([whole_ocr_df,page_ocr_df],ignore_index=True)
                

            preprocessed_page_images.append(preprocessed_page_image)
        
        if output_type == 'df':
            return whole_ocr_df
        elif output_type == 'hocr':
            return PdfUtils.df_to_hocr(whole_ocr_df,preprocessed_page_images)
        elif output_type == 'pdf':
            hocr_output = PdfUtils.df_to_hocr(whole_ocr_df,preprocessed_page_images)
            PdfUtils.hocr_to_pdf(hocr_output,"final_output.pdf",preprocessed_page_images)

    
        



if __name__ == "__main__":

    input = {
        "mode" : "img",
        "img_dir" : "./test/one_img"
    }

    languages=[{"lang":"en","model":"trocr"},{"lang":"sin","model":"trocr"}]

    MultiModelOCR.multi_page_pipeline([cv2.imread("./test/test_images/page_0.jpg"),cv2.imread("./test/test_images/page_1.jpg")],languages,'pdf')

    
    
