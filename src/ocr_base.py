

from abc import ABC, abstractmethod


class OCRCore(ABC):
    @abstractmethod
    def recognize_text(self, image):
        """Recognize text from the given image.

        Args:
            image: The input image from which to recognize text.

        Returns:
            A list of recognized text strings.
        """
        pass

    @abstractmethod
    def get_model_info(self):
        """Get information about the OCR model.

        Returns:
            A dictionary containing model information.
        """
        pass


    def time_reader(self, start_time, end_time):
        """Get the time taken for the OCR recognition.

        Returns:
            Time taken in seconds.
        """
        pass


    def save_to_csv(self, result):
        """Save the OCR result to a CSV file.

        Args:
            result: The OCR result to save.
        """
        pass

    def draw_bounding_boxes(self, image_path, ocr_data, output_path):
        """Draw bounding boxes on the image based on OCR data"""
        pass

    @abstractmethod
    def bounding_boxes(self, ocr_data):
        """bounding boxes on the image based on OCR data"""