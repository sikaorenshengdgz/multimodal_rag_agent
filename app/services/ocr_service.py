from pathlib import Path
from rapidocr import RapidOCR


# 初始化 OCR 引擎
ocr_engine = RapidOCR()


def extract_text(image_path: str) -> str:
    """
    从图片中提取文字
    """

    image = Path(image_path)

    if not image.exists():
        raise FileNotFoundError(f"图片不存在：{image_path}")

    # 执行 OCR 识别
    result = ocr_engine(str(image))

    # 提取识别出的文字
    if not result.txts:
        return ""

    return "\n".join(result.txts)


if __name__ == "__main__":

    image_path = input("请输入图片路径：")

    try:
        text = extract_text(image_path)

        print("\n========== OCR 识别结果 ==========")

        if text:
            print(text)
        else:
            print("图片中没有识别到文字。")

    except Exception as e:
        print(f"OCR 识别失败：{e}")