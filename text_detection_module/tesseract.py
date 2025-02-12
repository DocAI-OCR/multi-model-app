from .detect import DetectText
import pytesseract
from pytesseract import Output
import cv2
import pandas as pd

class TesseractTextDetect(DetectText):
    def detect_lines(self, doc_img_gray):
        return self.__detect_txt(doc_img_gray,"line")
    

    def detect_words(self, doc_img_gray):
        return self.__detect_txt(doc_img_gray,"word")
    
    def detect_hierarchy(self,doc_img_gray):
        df = pytesseract.image_to_data(doc_img_gray,lang="sin+eng", output_type=Output.DATAFRAME)
        return df
    
    @staticmethod
    def __detect_txt(doc_img_gray,type):
        if type == "word":
            level = 5
        elif type == "line":
            level = 4
        elif type == "paragraph":
            level = 3
        else:
            level = 5 # detect words by default

        elements=[]
        results = pytesseract.image_to_data(doc_img_gray, output_type=pytesseract.Output.DICT)
        for i in range(len(results['level'])):
            if results['level'][i] == level:
                element = {}
                element["bbox"] = (results['left'][i], results['top'][i], results['width'][i], results['height'][i])
                element["text"] = results['text'][i]
                element["conf"] = results['conf'][i]
                elements.append(element)
        return elements