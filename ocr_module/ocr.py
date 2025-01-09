from abc import ABC,abstractmethod
class OCR(ABC):
    @abstractmethod
    def process(self,text_line_img):
        """
        Args:
            text_line_img : grayscale opencv image

        Returns:
            string: OCR text (unicode)
        """
        pass