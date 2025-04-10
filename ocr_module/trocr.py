from ocr_module.ocr import OCR
# from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import cv2
import torch
import os
dirname = os.path.dirname(__file__)
# Path to the trained model 
sin_model_path = os.path.join(dirname,"./models/sinhala/model")
sin_processor_path= os.path.join(dirname,"./models/sinhala/processor")
en_model_path = os.path.join(dirname,"./models/english/trocr-small-printed")
en_processor_path= os.path.join(dirname,"./models/english/trocr-small-printed")

# Determine device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class TrOCR (OCR):   
    def process():
        pass 

    def batch_process(self, page_img, bbox_list,lang='si', batch_size=50):
        """
        Args:
            page_img (opencv image): opencv image of whole pdf page
            bbox_list (list): list of dictionaries with keys, "bbox"
            batch_size (int): Number of images to process at once (default is 8)

        Returns:
            list: list of dictionaries with keys, "bbox", "text"
        """
        
         # Load the trained model and processor
        if lang == "sin":
            processor = TrOCRProcessor.from_pretrained(sin_processor_path)
            model = VisionEncoderDecoderModel.from_pretrained(sin_model_path)
        elif lang == "eng":
            processor = TrOCRProcessor.from_pretrained(en_processor_path)
            model = VisionEncoderDecoderModel.from_pretrained(en_model_path)
        else:
            raise ValueError(f"Unexpected language {lang}")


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
            pixel_values = processor(images=batch_images, return_tensors="pt").pixel_values.to(device)

            # Perform batch inference
            with torch.no_grad():
                generated_ids = model.generate(pixel_values)

            # Decode predictions
            decoded_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)

            # Update the corresponding boxes
            for j, text in enumerate(decoded_texts):
                result_index = batch_start + j
                bbox_list[result_index]["text"] = text

        return bbox_list
    
    def batch_process_cropped_images(self, cropped_images, lang='si', batch_size=10):
                
        # Load the trained model and processor
        if lang == "sin":
            processor = TrOCRProcessor.from_pretrained(sin_processor_path)
            model = VisionEncoderDecoderModel.from_pretrained(sin_model_path)
        elif lang == "eng":
            processor = TrOCRProcessor.from_pretrained(en_processor_path)
            model = VisionEncoderDecoderModel.from_pretrained(en_model_path)
        else:
            raise ValueError(f"Unexpected language {lang}")

        all_decoded_text = []

        # Process images in batches
        i=0
        for batch_start in range(0, len(cropped_images), batch_size):
            print(lang,"batch ",i," start ",batch_start ," of ", len(cropped_images))
            i+=1
            # Slice the batch
            batch_images = cropped_images[batch_start:batch_start + batch_size]

            # Preprocess the batch of images
            pixel_values = processor(images=batch_images, return_tensors="pt").pixel_values.to(device)

            # Perform batch inference
            with torch.no_grad():
                generated_ids = model.generate(pixel_values)

            # Decode predictions
            batch_decoded_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
            # print("batch_decoded_texts",len(batch_decoded_texts),batch_decoded_texts)
            all_decoded_text.extend(batch_decoded_texts)
        # print("all_decoded_text",all_decoded_text)
        return all_decoded_text

