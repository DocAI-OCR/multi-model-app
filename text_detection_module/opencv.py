from .detect import DetectText
import cv2
import numpy as np


# Text detection component to be implemented using openCV
class OpencvTextDetect(DetectText):
    def detect_lines(self, doc_img_gray):
        # To be implemented
        pass
    def detect_words(self,line_img):
        """
        Detect words in a grayscale text line image using OpenCV.
        The detected word bounding boxes will extend from the top to the bottom
        of the input image.
        
        Returns a list of dictionaries with:
        - "bbox": (left, top, width, height)
        - "text": empty string
        - "conf": default value (-1)
        
        Parameters:
            doc_img_gray (numpy.ndarray): Grayscale image containing a text line.
            
        Returns:
            list: A list of dictionaries, each representing a word.
        """
        if len(line_img.shape) == 3 and line_img.shape[2] == 3:
            doc_img_gray = cv2.cvtColor(line_img, cv2.COLOR_BGR2GRAY)
        else:
            doc_img_gray = line_img
        # Apply an inverse binary threshold using Otsu's method.
        # The text becomes white on a black background.
        _, thresh = cv2.threshold(doc_img_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Use a horizontal rectangular kernel to connect individual letters into words.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        dilated = cv2.dilate(thresh, kernel, iterations=1)
        
        # Find external contours corresponding to word regions.
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        elements = []
        full_height = doc_img_gray.shape[0]
        
        for cnt in contours:
            x, _, w, _ = cv2.boundingRect(cnt)
            element = {
                "bbox": (x, 0, w, full_height),
                "text": "",
                "conf": -1
            }
            elements.append(element)
        
        # Sort the detected words from left to right based on the x-coordinate.
        elements = sorted(elements, key=lambda e: e["bbox"][0])
        
        return elements