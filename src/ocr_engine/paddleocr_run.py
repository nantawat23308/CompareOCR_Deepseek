import cv2
from PIL import Image, ImageDraw
import paddlex
import pandas as pd
from src.ocr_base import OCRCore
from pathlib import Path
current_path = Path(__file__).parent.resolve()
from paddlex import create_pipeline
model_dir = current_path.joinpath('paddle')
text_detection_model_path = model_dir.joinpath('PP-OCRv5_mobile_det_infer')
text_recognition_model_path = model_dir.joinpath('PP-OCRv5_mobile_rec_infer')
text_line_orientation_model_path = model_dir.joinpath('PP-LCNet_x1_0_textline_ori_infer')
pipeline_config = {
    "pipeline": "OCR",
    "device": "cpu",
    "config": {
        "pipeline_name": "OCR",
        "use_doc_preprocessor": False,
        "text_type": "general",
        "SubModules": {
            "TextDetection": {
                "module_name": "text_detection",
                "model_name": "PP-OCRv5_mobile_det",
                "model_dir": text_detection_model_path,
                "limit_side_len": 64,
                "limit_type": "min",
                "max_side_limit": 4000,
                "thresh": 0.3,
                "box_thresh": 0.6,
                "unclip_ratio": 1.5,
            },
            "TextLineOrientation": {
                "module_name": "textline_orientation",
                "model_name": "PP-LCNet_x1_0_textline_ori",
                "model_dir": text_line_orientation_model_path,
                "batch_size": 6,
            },
            "TextRecognition": {
                "module_name": "text_recognition",
                "model_name": "PP-OCRv5_mobile_rec",
                "model_dir": text_recognition_model_path,
                "batch_size": 6,
                "score_thresh": 0.0,
            },
        },
    },
}

# pipeline = create_pipeline(**pipeline_config)

class PaddleOCRWrapper(OCRCore):

    def __init__(self):
        lang = 'en'
        use_angle_cls = True
        self.color = (0, 255, 0)
        self.thickness = 2


        print(f"Using PaddleOCR model directory: {model_dir}")
        self.ocr = create_pipeline(**pipeline_config) # pipeline
        # self.ocr = PaddleOCR(
        #     lang=lang,
        #     text_detection_model_dir=text_detection_model_path,
        #     text_recognition_model_dir=text_recognition_model_path,
        #     textline_orientation_model_dir=text_line_orientation_model_path
        #
        #
        # )

    def recognize_text(self, image_path: str | bytes) -> list:
        output = self.ocr.predict(
            input=image_path,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
            text_det_limit_side_len=1,
            text_det_thresh=0.4,
            text_det_box_thresh=0.1,
            text_det_unclip_ratio=1,
        )

        return next(output)

    def get_model_info(self) -> dict:
        model_info = {
            "model_name": "PaddleOCR",
            "version": paddlex.__version__,
            }
        return model_info

    def save_to_csv(self, result):
        print("OCR Result Keys:", result.keys())
        # list_bbox = ["dt_polys", "rec_texts", "rec_scores", "rec_polys", "rec_boxes"]

        save_data = []
        for idx in range(len(result["rec_texts"])):
            save_data.append(
                {
                    "text": result["rec_texts"][idx],
                    "score": result["rec_scores"][idx],
                    "bbox": result["rec_polys"][idx].tolist(),
                }
            )
        df = pd.DataFrame(save_data)
        df.to_csv('paddle_result.csv', index=False)

    def draw_bounding_boxes(self, image_path, ocr_data, output_path):
        """Draw bounding boxes on the image based on OCR data"""
        image_save = cv2.imread(image_path)
        for idx in range(len(ocr_data["rec_texts"])):
            box = ocr_data["rec_polys"][idx]
            top_left = (box[0][0], box[0][1])
            top_right = (box[1][0], box[1][1])
            bottom_right = (box[2][0], box[2][1])
            bottom_left = (box[3][0], box[3][1])
            cv2.rectangle(image_save, top_left, bottom_right, self.color, self.thickness)
            cv2.putText(image_save, ocr_data["rec_texts"][idx], (top_left[0], top_left[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color, self.thickness)
        cv2.imwrite(output_path, image_save)

    def bounding_boxes(self, ocr_data):
        """bounding boxes on the image based on OCR data"""
        bounding_box = []
        for idx in range(len(ocr_data["rec_texts"])):
            box = ocr_data["rec_polys"][idx]
            text = ocr_data["rec_texts"][idx]
            top_left = (box[0][0], box[0][1])
            top_right = (box[1][0], box[1][1])
            bottom_right = (box[2][0], box[2][1])
            bottom_left = (box[3][0], box[3][1])
            bounding_box.append(([top_left, top_right, bottom_right, bottom_left], text))
        return bounding_box

if __name__ == "__main__":
    ocr = PaddleOCRWrapper()
    image = "..."
    result = ocr.recognize_text(image)
    # Draw
    bounding_boxes = ocr.draw_bounding_boxes(image, result, "paddle_ocr_output.jpg")

