import cv2
import os
import sys
import matplotlib.pyplot as plt

# Add the parent directory to the system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from text_detection_module.tesseract import TesseractTextDetect

test_images_folder = './test_images' 

# Function to draw bounding boxes on an image
def draw_bounding_boxes(image, elements):
    for element in elements:
        x, y, w, h = element['bbox']
        text = element['text']
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw rectangle
        cv2.putText(image, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)  # Add text
    return image

# Show image with Matplotlib
def show_image_with_matplotlib(image, title):
    plt.figure(figsize=(10, 8))
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis("off")
    plt.show()

# Testing the TesseractTextDetect class
def test_text_detect():
    # Initialize TesseractTextDetect
    tesseract_detector = TesseractTextDetect()

    # Process each image in the folder
    for image_name in os.listdir(test_images_folder):
        image_path = os.path.join(test_images_folder, image_name)
        doc_img = cv2.imread(image_path)
        doc_img_gray = cv2.cvtColor(doc_img, cv2.COLOR_BGR2GRAY)

        # Test detect_lines method
        lines = tesseract_detector.detect_lines(doc_img_gray)
        image_with_lines = draw_bounding_boxes(doc_img.copy(), lines)
        print("lines",lines)
        # Show image with line bounding boxes
        show_image_with_matplotlib(image_with_lines, f"Tesseract Lines - {image_name}")

        # Test detect_words method
        words = tesseract_detector.detect_words(doc_img_gray)
        image_with_words = draw_bounding_boxes(doc_img.copy(), words)
        print("words",words)
        # Show image with word bounding boxes
        show_image_with_matplotlib(image_with_words, f"Tesseract Words - {image_name}")

if __name__ == "__main__":
    test_text_detect()
