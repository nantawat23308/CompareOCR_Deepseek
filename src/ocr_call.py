from src import ocr_engine

class OcrCall:
    """A class to handle OCR operations using different OCR engines.

    Engines supported:
        - EasyOCR
        - DeepSeekOCR
        - PaddleOCR
    """
    def __init__(self, engine_name: str):
        self.engine_name = engine_name
        self.engine = self._initialize_engine(engine_name)

    def _initialize_engine(self, engine_name: str):
        if engine_name == "EasyOCR":
            return ocr_engine.EasyOCR()
        elif engine_name == "DeepSeekOCR":
            return ocr_engine.DeepSeekOCRServ()
        elif engine_name == "PaddleOCR":
            return ocr_engine.PaddleOCRWrapper()
        else:
            raise ValueError(f"Unsupported OCR engine: {engine_name}")

    def recognize_text(self, image: str | bytes) -> list:
        return self.engine.recognize_text(image)

    def get_model_info(self) -> dict:
        return self.engine.get_model_info()

    def draw_bounding_boxes(self, image_path, ocr_data, output_path):
        if hasattr(self.engine, 'draw_bounding_boxes'):
            self.engine.draw_bounding_boxes(image_path, ocr_data, output_path)
        else:
            raise NotImplementedError(f"draw_bounding_boxes not implemented for {self.engine_name}")

if __name__ == '__main__':
    ocr_call = OcrCall(engine_name="PaddleOCR")
    print(ocr_call.get_model_info())
    # Add code to test recognize_text and draw_bounding_boxes methods as needed
    image_path = "..."
    result = ocr_call.recognize_text(image_path)
    print("OCR Result:")
    print(result)