from abc import ABC,abstractmethod
# import model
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