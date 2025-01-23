from abc import ABC,abstractmethod

class DetectText(ABC):
    
    @staticmethod
    @abstractmethod
    def detect_lines(self, doc_img_gray):
        """
        Args:
            doc_img_gray : grayscale opencv image of document

        Returns:
            list of lists: bboxes
        """
    @staticmethod
    @abstractmethod
    def detect_words(self, doc_img_gray):
        """
        Args:
            doc_img_gray : grayscale opencv image of document

        Returns:
            list of lists: bboxes
        """
    @staticmethod
    def transform_word_bbox_wrt_to_lines_to_doc_img(self,word_bbox_wrt_line,line_bbox_wrt_doc_img):
        """
        Args:
            word_bbox_wrt_line: bbox of detected words wrt to detected line
            line_bbox_wrt_doc_img: bbox of line 

        Returns:
            bboxes of words wrt doc_img(whole image)
        """
        # To be implemented
        pass