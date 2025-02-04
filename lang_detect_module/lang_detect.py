from abc import ABC,abstractmethod
import torch
from torchvision import transforms
from PIL import Image
from lang_detect_module.classifier import TextLanguageClassifier
class LangDetect(ABC):
    
    @abstractmethod
    def detect_language(word_img):
        """
        Args:
            word_img : processed opencv image of word

        Returns:
            language
        """

class EngOrSin(LangDetect):
    def detect_language(word_img):
        # inference model
        # To be implemented
        return "sin" # or "en"
    
    def classify(page_img,bboxes):
        return {
            "sin" : [], #list of dictionaries with key bbox
            "en" : []   #list of dictionaries with key bbox
        }
    


    def batch_detect_language(images, batch_size=32, model=None, device=None):
        """
        Run batch language detection on a list of PIL.Image objects using the trained model.
        
        Parameters:
            images (list of PIL.Image): List of word images.
            batch_size (int): Number of images to process per batch.
            model (torch.nn.Module, optional): The language detection model.
                If None, the model will be loaded from the saved file.
            device (torch.device, optional): Device to run inference on.
                If None, it will be set to 'cuda' if available, else 'cpu'.
        
        Returns:
            List[str]: A list of predicted language codes corresponding to each image ("en" for English, "si" for Sinhala).
        """
        # Set the device if not provided
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load the model if not provided
        if model is None:
            model_path = './lang_detect_module/models/Copy of language_detect_model.pth'
            model = torch.load(model_path, map_location=device)
            model.eval()
        
        # Define the same transform used during training
        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]), # for color images
        ])
        
        # Preprocess all images
        transformed_images = [transform(img) for img in images]
        
        # Process in batches and collect predictions
        predictions = []
        with torch.no_grad():
            for i in range(0, len(transformed_images), batch_size):
                batch = transformed_images[i:i+batch_size]
                # Stack into a single tensor and move to device
                batch_tensor = torch.stack(batch).to(device)
                # Forward pass: model output shape is (batch_size, 2)
                outputs = model(batch_tensor)
                # Get predicted class indices
                _, preds = torch.max(outputs, dim=1)
                #   0 -> English ("en"), 1 -> Sinhala ("si")
                for pred in preds:
                    predictions.append("en" if pred.item() == 0 else "si")
        return predictions
