from detect import DetectText
import cv2
import numpy as np

# Text detection component to be implemented using openCV
class OpencvTextDetect(DetectText):
    def detect_lines(self, doc_img_gray):
        # To be implemented
        pass

    def detect_words(self, doc_img_gray):

        #--------- Remove later if preprocessing part implemented seperately --------
        # Preprocess the image (e.g., convert to grayscale, apply thresholding)
        gray = cv2.cvtColor(doc_img_gray, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        #-----------------------------------------------------------------------------

        # Find contours of individual letters
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Create bounding boxes for contours
        bounding_boxes = [cv2.boundingRect(contour) for contour in contours]

        #--------- Merge the bounding boxes to get the word bounding boxes ---------------------------------------
        # Calculate the average width of bounding boxes
        avg_width = sum([w for _, _, w, _ in bounding_boxes]) / len(bounding_boxes)

        # Set the threshold dynamically based on average width
        horizontal_threshold = avg_width * 0.5  # Adjust factor as needed

        # Sort bounding boxes by x-coordinate
        bounding_boxes = sorted(bounding_boxes, key=lambda x: x[0])
        merged_boxes = []

        for box in bounding_boxes:
            if not merged_boxes:
                merged_boxes.append(box)
                continue

            x, y, w, h = box
            last_x, last_y, last_w, last_h = merged_boxes[-1]

            # Check if the boxes are close enough horizontally
            if x <= last_x + last_w + horizontal_threshold:
                # Merge the boxes
                new_x = min(x, last_x)
                new_y = min(y, last_y)
                new_w = max(x + w, last_x + last_w) - new_x
                new_h = max(h, last_h)  # Keep the maximum height
                merged_boxes[-1] = (new_x, new_y, new_w, new_h)
            else:
                merged_boxes.append(box)

        return merged_boxes