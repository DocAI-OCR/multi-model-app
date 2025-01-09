from detect import DetectText
import pytesseract
import cv2

class TesseractTextDetect(DetectText):
    def detect_lines(self, doc_img_gray):
        # To be implemented
        pass
    def detect_words(self, doc_img_gray):
        # Use pytesseract to get word-level bounding boxes

        data = pytesseract.image_to_data(doc_img_gray, output_type=pytesseract.Output.DICT)
        # x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
        return data