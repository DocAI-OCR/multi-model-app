from abc import ABC,abstractmethod
class OCR(ABC):
    @staticmethod
    @abstractmethod
    def process(self,text_line_img):
        """
        Args:
            text_line_img : grayscale opencv image

        Returns:
            string: OCR text (unicode)
        """
    
    @staticmethod
    @abstractmethod
    def batch_process(self, page_img,bbox_list):
        """
        Args:
            page_img (opencv image): opencv image of whole pdf page
            bbox_list (list): list of dictionaries with keys, "bbox"

        Returns:
            list: list of dictionaries with keys, "bbox","text"
        """

        
    