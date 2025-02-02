from ocr_module.ocr import OCR
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import cv2
import torch

# Path to the trained model on Google Drive
sin_model_path = r"D:\Academic\FYP\multi-model-app\ocr_module\models\sinhala\model"  # Replace with the correct path
sin_processor_path= r"D:\Academic\FYP\multi-model-app\ocr_module\models\sinhala\processor"
# Determine device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class EnglishOCR (OCR):
    def process(self, text_line_img):
        """
        Args:
            text_line_img (opencv image): opencv image of cropped single line text segment

        Returns:
            string: ocr text
        """
        # To be implemented
        return "English Text"
    
    def batch_process(self, page_img,bbox_list):
        """
        Args:
            page_img (opencv image): opencv image of whole pdf page
            bbox_list (list): list of dictionaries with keys, "bbox"

        Returns:
            list: list of dictionaries with keys, "bbox","text"
        """

        return [{"bbox":[1,2,3,4],"test":"English Text"}]
    

class SinhalaOCR (OCR):
    def process(self, text_line_img):
        """
        Args:
            text_line_img (opencv image): opencv image of cropped single line text segment

        Returns:
            string: ocr text
        """
        # To be implemented
        return "සිංහල පාඨය"
    

    def batch_process(self, page_img, bbox_list, batch_size=10):
        """
        Args:
            page_img (opencv image): opencv image of whole pdf page
            bbox_list (list): list of dictionaries with keys, "bbox"
            batch_size (int): Number of images to process at once (default is 8)

        Returns:
            list: list of dictionaries with keys, "bbox", "text"
        """
        
        # Load the trained model and processor
        sin_processor = TrOCRProcessor.from_pretrained(sin_processor_path)
        sin_model = VisionEncoderDecoderModel.from_pretrained(sin_model_path)

        cropped_images = []
        i = 0
        for box in bbox_list:
            x, y, width, height = box["bbox"]
            x2 = x + width
            y2 = y + height

            # For cropping the image using OpenCV
            word_img = page_img[y:y2, x:x2]

            if word_img is None or word_img.size == 0:
                print(f"Warning: Image {i} is empty and will not be saved.")
            else:
                cv2.imwrite(f"./images/{i}.jpg", word_img)
                cropped_images.append(word_img)
            i += 1

        # Initialize result list
        results = []

        # Process images in batches
        for batch_start in range(0, len(cropped_images), batch_size):
            # Slice the batch
            batch_images = cropped_images[batch_start:batch_start + batch_size]

            # Preprocess the batch of images
            pixel_values = sin_processor(images=batch_images, return_tensors="pt").pixel_values.to(device)

            # Perform batch inference
            with torch.no_grad():
                generated_ids = sin_model.generate(pixel_values)

            # Decode predictions
            decoded_texts = sin_processor.batch_decode(generated_ids, skip_special_tokens=True)

            # Update the corresponding boxes
            for j, text in enumerate(decoded_texts):
                result_index = batch_start + j
                bbox_list[result_index]["text"] = text

        return bbox_list
