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
from multiprocessing import cpu_count
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing.dummy import Pool



load_dotenv()
default_dpi = int(os.getenv("DPI"))
max_pdf_page_count = int(os.getenv("MAX_PDF_PAGES"))

class MultiModelOCR:
    def single_page_pipeline(pdf_img, df, languages=[{"lang":"sin","model":"trocr"},{"lang":"eng","model":"trocr"}],padding=10):
        
        img_width, img_height = pdf_img.size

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
            word_img = pdf_img.crop((new_left, new_top, new_right, new_bottom))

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
            # start=time.time()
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
            # print("Time to predict language : ",time.time()-start )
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
        # start=time.time()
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
        # print("Time to inference page",time.time()-start)
        return df


    def _process_page(args):
        img_num, page_image, page_df, languages = args
        # start = time.time()
        page_ocr_df = MultiModelOCR.single_page_pipeline(pdf_img=page_image,df=page_df, languages=languages)
        page_hocr_output = PdfUtils.df_to_hocr(df=page_ocr_df, scan_res=f"{default_dpi}_{default_dpi}")
        # print(f"Total time for page {img_num} : {time.time() - start}")
        return page_ocr_df, page_hocr_output


    def _image_to_df(pdf_img):
        tesseract_text_detector = TesseractTextDetect()

        # Preprocess pdf image
        #TODO
        preprocessed_img_pil = ImgPreprocess.preprocess(pdf_img)

        df = tesseract_text_detector.detect_hierarchy(preprocessed_img_pil)

        return preprocessed_img_pil, df
    
    def multi_page_pipeline(page_images, languages, output_type='pdf', output_pdf_path="ocr_output.pdf"):
        preprocessed_page_images = []
        page_dfs = []

        # start =time.time()
        with ThreadPoolExecutor() as executor:
                futures = {executor.submit(MultiModelOCR._image_to_df, img): img for img in page_images}

                for future in as_completed(futures):
                    try:
                        preprocessed_img, df = future.result()
                        preprocessed_page_images.append(preprocessed_img)
                        page_dfs.append(df)
                    except Exception as e:
                        print(f"Word detection failed: {e}")
        # print("Time to word detect : ",time.time()-start)
        n_processes = min(max_pdf_page_count,len(page_images),cpu_count())
        with Pool(processes=n_processes) as pool:
            args = [(i, img, page_dfs[i], languages) for i, img in enumerate(page_images)]
            results = pool.map(MultiModelOCR._process_page, args)

        page_ocr_df_list, page_hocrs_list = zip(*results)

        if output_type == 'hocr':
            return list(page_hocrs_list), list(preprocessed_page_images)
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

    
    
