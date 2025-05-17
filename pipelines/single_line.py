from utils.img import ImgPreprocess
from text_detection_module.tesseract import TesseractTextDetect
from text_detection_module.opencv import OpencvTextDetect
from ocr_module.ocr_factory import OCRFactory
from utils.pdf import PdfUtils
from lang_detect_module.lang_detect import EngOrSin
import os
import cv2
import re
from PIL import Image
import pandas as pd
import numpy as np
from pdf2image import convert_from_path
import os

class MultiModelOCR:
    def single_line_pipeline(line_img,languages,padding):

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

        line_img_pil =  Image.fromarray(line_img)
        img_width, img_height = line_img_pil.size
            
        tesseract_detector = TesseractTextDetect()
        opencv_detector = OpencvTextDetect()
        # print("lang_and_model",lang_and_model)
        all_word_images_bboxes = tesseract_detector.detect_words(line_img)
        # print("all_word_images_bboxes",all_word_images_bboxes)

        all_word_images =[]
        all_word_indices = []
        

        for idx, word in enumerate(all_word_images_bboxes):
            bbox = word['bbox']
            # confidence = int (word['conf'])
            # if confidence<5:
            #     continue
            left   = int(bbox[0])
            top    = int(bbox[1])
            width  = int(bbox[2])
            height = int(bbox[3])

            right  = left + width
            bottom = top + height
            
            new_left = max(left - padding, 0)
            new_top = 0 # max(top - padding, 0)
            new_right = min(right + padding, img_width)
            new_bottom = img_height #min(bottom + padding, img_height)

            # Crop image with padding
            word_img = line_img_pil.crop((new_left, new_top, new_right, new_bottom))

            # # Crop the word image
            # word_img = line_img_pil.crop((left, top, right, bottom))
            # word_img.save(f"./test/words/{idx}.jpg")
            
            all_word_indices.append(idx)
            all_word_images.append(word_img)

        
        final_output = [word.get("text", None) for word in all_word_images_bboxes] #[None]*(len(all_word_indices))
        # print("final_output: ",final_output)
        english_indices = []
        english_images = []
        sinhala_indices = []
        sinhala_images = []

        if(len(lang_and_model)==1):
            if lang_and_model[0]['lang'] == "sin":
                sinhala_indices = all_word_indices
                sinhala_images = all_word_images
            elif lang_and_model[0]['lang'] == "eng":
                english_indices = all_word_indices
                english_images = all_word_images
            else:
                raise ValueError(f"Unexpected language {lang_and_model[0]['lang']}")
        else:

            predicted_languages = EngOrSin.batch_detect_language(all_word_images)
            # print("predicted_languages: ",predicted_languages)

            for i, lang in enumerate(predicted_languages):
                if all_word_images_bboxes[i]["text"] is None:
                    pass
                if not lang in ["eng","sin"]:
                    raise ValueError (f"Invalid value for language {lang}")
                
                if lang == "sin" and bool(re.match(r"^[A-Za-z ,.!?\"'()-]+$", all_word_images_bboxes[i]["text"])):
                    sinhala_indices.append(all_word_indices[i])
                    sinhala_images.append(all_word_images[i])
                    
                elif lang == "eng" and not bool(re.match(r"^[A-Za-z ,.!?\"'()-]+$", all_word_images_bboxes[i]["text"])):
                    english_indices.append(all_word_indices[i])
                    english_images.append(all_word_images[i])           
                    # sinhala_images.append(cv2.cvtColor(np.array(all_word_images[i]), cv2.COLOR_RGB2BGR))                
            # print("english_indices",len(english_indices),len(english_images))
            # print("sinhala_indices",len(sinhala_indices),len(sinhala_images))
            # print("all_word_indices",len(all_word_indices),len(all_word_images))


        ocr_models = {}
        for i in lang_and_model:
            lang = i["lang"]
            model_type = i["model"]
            try:
                ocr_models[lang] = OCRFactory.get_model(lang, model_type)
            except ValueError as e:
                print(e)
        
        # Update the DataFrame with the recognized text
        # Process the English group.
        if english_images:
            english_texts = ocr_models['eng'].batch_process_cropped_images(cropped_images=english_images,lang = 'eng+sin' #if len(lang_and_model) == 1 else 'eng+sin'
                                                                           )
            # print("english_texts",english_texts)
            for idx, text in zip(english_indices, english_texts):
                # print(idx,text)
                final_output[idx] = text

        # Process the Sinhala group.
        if sinhala_images:
            sinhala_texts = ocr_models['sin'].batch_process_cropped_images(cropped_images=sinhala_images,lang = 'sin+eng' #if len(lang_and_model) == 1 else 'sin+eng'
                                                                           )
            # print("sinhala_texts",sinhala_texts)
            for idx, text in zip(sinhala_indices, sinhala_texts):
                final_output[idx] = text
        
        cleaned_words = [word.replace("\n", "") for word in final_output]
        return " ".join(cleaned_words)



# if __name__ == "__main__":

#     line_img = cv2.imread("./test/line_images/Screenshot 2025-02-09 142737.png")
#     languages = ["sin","eng"]
    
#     MultiModelOCR.single_line_pipeline(line_img,languages)