import os
import time
import cv2
from openai import OpenAI
import base64
import re
import ast
from src.ocr_base import OCRCore
from dotenv import load_dotenv
load_dotenv()

class DeepSeekOCRServ(OCRCore):
    def __init__(self):
        self.result = []
        self.model = "deepseek-ai/DeepSeek-OCR"
        self.host = os.getenv("HOST_OCR_ENDPOINT")
        self.timeout = 3600
        self.client = OpenAI(
            api_key="EMPTY",
            base_url=self.host,
            timeout=self.timeout
        )
        self._prompt = "<image>\n<|grounding|>OCR this image."
        self.image = None

    @property
    def prompt(self) -> str:
        return self._prompt

    @prompt.setter
    def prompt(self, prompt: str):
        self._prompt = prompt

    def get_model_info(self):
        model_info = {
            "model_name": self.model,
            "version": "1.0.0",
        }
        return model_info

    def __build_messages(self, image_base64):
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": self._prompt
                    }
                ]
            }
        ]
        return messages

    def recognize_text(self, image):
        self.image = cv2.imread(image)
        image_base64 = self.encode_image(image)
        messages = self.__build_messages(image_base64)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=2048,
            temperature=0.0,
            extra_body={
                "skip_special_tokens": False,
                # args used to control custom logits processor
                "vllm_xargs": {
                    "ngram_size": 30,
                    "window_size": 90,
                    # whitelist: <td>, </td>
                    "whitelist_token_ids": [128821, 128822],
                },
            },
        )
        return response.choices[0].message.content



    @staticmethod
    def encode_image(image_path):
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")


    @staticmethod
    def extract_text_with_bounding_boxes(ocr_result):
        pairs = re.findall(
            r"<\|ref\|>(.*?)<\|/ref\|>\s*<\|det\|>(.*?)<\|/det\|>", ocr_result,
            flags=re.DOTALL,
        )
        result = []
        for ref_text, det_text in pairs:
            ref_clean = ref_text.strip()
            det_value = det_text.strip()
            # try to parse det as Python literal (e.g., [[..]])
            try:
                det_parsed = ast.literal_eval(det_value)
            except Exception:
                det_parsed = det_value
            result.append({"ref": ref_clean, "det": det_parsed})
        return result

    def bounding_boxes(self, ocr_data):
        """bounding boxes on the image based on OCR data"""
        ocr_data = self.extract_text_with_bounding_boxes(ocr_data)
        image_width, image_height = self.image.shape[1], self.image.shape[0]
        bounding_box = []
        for item in ocr_data:
            x1, y1, x2, y2 = item["det"][0]
            text = item["ref"]
            x1 = int(x1 / 999 * image_width)
            y1 = int(y1 / 999 * image_height)
            x2 = int(x2 / 999 * image_width)
            y2 = int(y2 / 999 * image_height)
            ### To OCR bounding box

            top_left = (x1, y1)
            top_right = (x1, y2)
            bottom_left = (x2, y1)
            bottom_right = (x2, y2)
            bounding_box.append(([top_left, top_right, bottom_right, bottom_left], text))

        return bounding_box

    def draw_bounding_boxes(self, image_path, ocr_data, output_path):
        """Draw bounding boxes on the image based on OCR data"""
        image_save = cv2.imread(image_path)
        ocr_data = self.extract_text_with_bounding_boxes(ocr_data)
        image_width, image_height = image_save.shape[1], image_save.shape[0]
        bounding_box = []
        for item in ocr_data:
            x1, y1, x2, y2 = item["det"][0]
            text = item["ref"]
            x1 = int(x1 / 999 * image_width)
            y1 = int(y1 / 999 * image_height)
            x2 = int(x2 / 999 * image_width)
            y2 = int(y2 / 999 * image_height)
            ### To OCR bounding box
            cv2.rectangle(image_save, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image_save, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        cv2.imwrite(output_path, image_save)


if __name__ == "__main__":
    ocr = DeepSeekOCRServ()
    image_path = ".../tests/images/sample1.png"

    start_time = time.time()
    result = ocr.recognize_text(image_path)
    end_time = time.time()

    print("OCR Result:")
    print(result)
    sec = end_time - start_time
    minute = sec // 60
    hour = minute // 60
    print(f"Time taken: {hour} hours, {minute % 60} minutes, {sec % 60:.2f} seconds")
    bounding_boxes = ocr.bounding_boxes(image_path, result)
    print("Bounding Boxes:")
    print(bounding_boxes)
