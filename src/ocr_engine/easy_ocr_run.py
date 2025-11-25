import cv2
import easyocr
from pathlib import Path
from src.ocr_base import OCRCore
import os
import time
current_path = Path(__file__).parent.resolve()

class EasyOCR(OCRCore):
    def __init__(self):
        model_dir = os.path.join(current_path, 'easyocr_model')
        self.reader = easyocr.Reader(
            lang_list=['en'],
            gpu=False,

            recognizer=True,
            download_enabled=False,
            model_storage_directory=model_dir,
        )
        self.result =  []
        self.color = (0, 255, 0)
        self.thickness = 2

    @property
    def result(self) -> list:
        return self._result

    @result.setter
    def result(self, value: list):
        self._result = value

    def recognize_text(self, image: str | bytes) -> list:
        start_time = time.time()
        image_data = cv2.imread(image)
        result = self.reader.readtext(image_data)
        end_time = time.time()
        self.time_reader(start_time, end_time)
        self.result = result
        return result

    def get_model_info(self) -> dict:
        model_info = {
            "model_name": "EasyOCR",
            "version": easyocr.__version__,
        }
        return model_info

    def time_reader(self, start_time, end_time) -> float:
        sec = end_time - start_time
        minute = sec // 60
        hour = minute // 60
        print(f"Time taken: {hour} hours, {minute % 60} minutes, {sec % 60:.2f} seconds")
        return sec

    def save_to_csv(self, result):
        import pandas as pd
        data = []
        for bbox, text, conf in result:
            data.append({'text': text, 'confidence': conf, 'bbox': bbox})

        df = pd.DataFrame(data)
        df.to_csv('ocr_result.csv', index=False)
        print("OCR result saved to ocr_result.csv")

    def draw_bounding_boxes(self, image_path, ocr_data, output_path):
        """Draw bounding boxes on the image based on OCR data"""
        image_save = cv2.imread(image_path)
        for bbox, text, conf in ocr_data:
            top_left = list(map(int, bbox[0]))
            bottom_right = list(map(int, bbox[2]))
            cv2.rectangle(image_save, top_left, bottom_right, self.color, self.thickness)
            cv2.putText(image_save, text, (top_left[0], top_left[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color, self.thickness)
        cv2.imwrite(output_path, image_save)

    def bounding_boxes(self, ocr_data):
        """bounding boxes on the image based on OCR data"""
        bounding_box = []
        for bbox, text, conf in ocr_data:
            bounding_box.append((bbox, text))
        return bounding_box

    def prepare_image(self, image_path, max_side=4000):
        resized_image = self.resize_to_limit(image_path, max_side)

        return resized_image

    @staticmethod
    def resize_to_limit(image_path, max_side=4000):
        img = cv2.imread(image_path)
        h, w = img.shape[:2]

        # If image already fits, return directly
        if max(h, w) <= max_side:
            return img

        scale = max_side / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized


if __name__ == "__main__":
    ocr = EasyOCR()
    image = ".../tests/images/sample1.png"

    result = ocr.recognize_text(image)
    print("OCR Result:")
    print(result)
    output = ".../tests/images/easyocr_output.png"
    ocr.draw_bounding_boxes(image, result, output)

