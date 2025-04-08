from utils.img import ImgPreprocess
from text_detection_module.tesseract import TesseractTextDetect
from ocr_module.ocr_factory import OCRFactory
from utils.pdf import PdfUtils
from utils.hocr import HocrHelper
from lang_detect_module.lang_detect import EngOrSin
import os
import cv2
from PIL import Image
import pandas as pd
import numpy as np
from pdf2image import convert_from_path
from dotenv import load_dotenv

load_dotenv()
default_dpi = os.getenv("DPI")

class MultiModelOCR:
    def single_page_pipeline(pdf_img,languages=[{"lang":"sin","model":"trocr"},{"lang":"eng","model":"trocr"}],padding=10):
        
        tesseract_text_detector = TesseractTextDetect()

        # Preprocess pdf image
        unwarped_img = ImgPreprocess.unwarp(pdf_img)
        #binary threshould
        # grayscale_image = cv2.cvtColor(unwarped_img, cv2.COLOR_BGR2GRAY)
        #TODO
        preprocessed_img = pdf_img
        preprocessed_img_pil =  pdf_img # Image.fromarray(preprocessed_img)
        img_width, img_height = preprocessed_img_pil.size

        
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
            
            new_left = max(left - padding, 0)
            new_top = max(top - padding, 0)
            new_right = min(right + padding, img_width)
            new_bottom = min(bottom + padding, img_height)

            # Crop image with padding
            word_img = preprocessed_img_pil.crop((new_left, new_top, new_right, new_bottom))

            # # Crop the word image
            # word_img = preprocessed_img_pil.crop((left, top, right, bottom))
            # word_img.save(f"./test/words/{idx}.jpg")
            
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
            elif languages[0]['lang'] == "eng":
                english_indices = all_word_indices
                english_images = all_word_images
            else:
                raise ValueError(f"Unexpected language {languages[0]['lang']}")
        else:

            predicted_languages = EngOrSin.batch_detect_language(all_word_images)
            # print("predicted_languages: ",predicted_languages)

            for i, lang in enumerate(predicted_languages):
                if lang == "eng":
                    english_indices.append(all_word_indices[i])
                    english_images.append(all_word_images[i])
                elif lang == "sin":
                    sinhala_indices.append(all_word_indices[i])
                    sinhala_images.append(all_word_images[i])
                    # sinhala_images.append(cv2.cvtColor(np.array(all_word_images[i]), cv2.COLOR_RGB2BGR))
                else:
                    raise ValueError (f"Invalid value for language {lang}")
            # print("english_indices",len(english_indices),len(english_images))
            # print("sinhala_indices",len(sinhala_indices),len(sinhala_images))
            # print("all_word_indices",len(all_word_indices),len(all_word_images))
        ocr_models = {}
        for i in languages:
            lang = i["lang"]
            model_type = i["model"]
            try:
                ocr_models[lang] = OCRFactory.get_model(lang, model_type)
            except ValueError as e:
                print(e)
        
        # Update the DataFrame with the recognized text
        # Process the English group.
        if english_images:
            english_texts = ocr_models['eng'].batch_process_cropped_images(cropped_images=english_images,lang = 'eng' if len(languages) == 1 else 'eng+sin'
)
            # print("english_texts",english_texts)
            for idx, text in zip(english_indices, english_texts):
                df.at[idx, 'text'] = text

        # Process the Sinhala group.
        if sinhala_images:
            sinhala_texts = ocr_models['sin'].batch_process_cropped_images(cropped_images=sinhala_images,lang = 'sin' if len(languages) == 1 else 'sin+eng')
            # print("sinhala_texts",sinhala_texts)
            for idx, text in zip(sinhala_indices, sinhala_texts):
                df.at[idx, 'text'] = text
       
        df = df.drop(df[(df['level'] == 5) & (df['conf'] < 5)].index)

        return df,preprocessed_img_pil


    def multi_page_pipeline(page_images,languages,output_type='pdf',output_pdf_path="ocr_output.pdf"):
        page_hocrs_list = []
        page_ocr_df_list = []
        preprocessed_page_images = []

        for img_num,page_image in enumerate(page_images):
            page_ocr_df,preprocessed_page_image = MultiModelOCR.single_page_pipeline(pdf_img=page_image,languages=languages)
            page_ocr_df_list.append(page_ocr_df)
            page_hocr_output = PdfUtils.df_to_hocr(df=page_ocr_df, scan_res=f"{default_dpi}_{default_dpi}")
            # print("page_hocr_output",page_hocr_output)
            page_hocrs_list.append(page_hocr_output)
            preprocessed_page_images.append(preprocessed_page_image)
        
        if output_type == 'hocr':
            return page_hocrs_list,preprocessed_page_images
        elif output_type == 'pdf':
            HocrHelper.hocr_to_pdf(page_hocrs_list, preprocessed_page_images, output_pdf_path)
            return PdfUtils.ocr_df_to_string(page_ocr_df_list)

    def ocr_pdf_file(input_pdf_path, languages):
        models ={
            "sin":"tesseract",
            "eng":"tesseract"
        }
        lang_and_model=[]
        for lang in languages:
            if lang not in models.keys():
                raise ValueError(f"No model defined for language{lang}")
            lang_and_model.append({
                "lang":lang,
                "model":models[lang]
            })

        # Convert PDF to list of page images using pdf2image
        page_images = convert_from_path(input_pdf_path, dpi=default_dpi)
        
        # Convert PIL images to OpenCV format (numpy arrays)
        opencv_images = [cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR) for page in page_images]

        # Extract the base name and directory for the input PDF
        base_name, _ = os.path.splitext(input_pdf_path)
        output_pdf_path = f"{base_name}_OCRed.pdf"

        # Call the multi_page_pipeline with the page images
        ocr_text= MultiModelOCR.multi_page_pipeline(page_images, languages=lang_and_model, output_type='pdf', output_pdf_path=output_pdf_path)

        return output_pdf_path,ocr_text
        



# if __name__ == "__main__":

#     input = {
#         "mode" : "img",
#         "img_dir" : "./test/one_img"
#     }


#     # x = MultiModelOCR.multi_page_pipeline([cv2.imread("./test/test_images/page_0.jpg"),cv2.imread("./test/test_images/page_1.jpg")],languages,'pdf')
#     # print(x)
#     #nfrjnf
#     MultiModelOCR.ocr_pdf_file("../test/one_img/page_0.pdf")

    
    
