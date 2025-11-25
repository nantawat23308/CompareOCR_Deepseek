from src.ocr_call import OcrCall
from pathlib import Path
import os
import glob
import time
import pandas as pd

def main():
    directory = "/path/to/your/image/directory"
    result_path = "/path/to/save/ocr/results"
    dict_map = {
        "PaddleOCR": "paddleocr",
        "EasyOCR": "easyocr",
        "DeepSeekOCR": "deepseekocr"
    }
    result_path = Path(result_path)
    path_list = [file for file in glob.glob(os.path.join(directory, '*')) if os.path.isfile(file) and file.lower().endswith(('.png', '.jpg', '.jpeg'))]
    dict_collector = []
    for k, v in dict_map.items():
        start_engine = time.perf_counter()
        ocr_call = OcrCall(engine_name=k)
        finish_engine = time.perf_counter()
        engine_time = finish_engine - start_engine
        print(f"Initialized OCR engine {k} in {engine_time:.2f} seconds")
        print(ocr_call.get_model_info())
        for idx, image_path in enumerate(path_list):
            print(f"Processing image {idx + 1}/{len(path_list)}: {image_path} with {k}")
            recognize_time = time.perf_counter()
            result = ocr_call.recognize_text(image_path)
            ocr_path = result_path.joinpath(v)
            ocr_path.mkdir(parents=True, exist_ok=True)
            output_image_path = ocr_path.joinpath(Path(image_path).name)
            ocr_call.draw_bounding_boxes(image_path, result, str(output_image_path))
            print(f"Processed {image_path} with {k}, saved to {output_image_path}")
            finish_time = time.perf_counter()
            time_taken = finish_time - recognize_time
            dict_collector.append({
                "engine": k,
                "engine_init_time_seconds": engine_time,
                "image_path": image_path,
                "time_taken_seconds": time_taken,
            })


        print(f"Completed OCR processing with {k}")
    df = pd.DataFrame(dict_collector)
    csv_output_path = result_path.joinpath("ocr_comparison_results.csv")
    df.to_csv(csv_output_path, index=False)


if __name__ == "__main__":
    main()