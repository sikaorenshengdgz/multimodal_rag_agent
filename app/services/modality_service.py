from pathlib import Path


def detect_modality(user_input: str) -> str:
    """
    判断用户输入属于文本还是图片。
    """

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tiff"
    }

    user_input = user_input.strip()

    # 判断是否为空
    if not user_input:
        return "unknown"

    input_path = Path(user_input)

    # 判断是否为真实存在的图片文件
    if input_path.is_file() and input_path.suffix.lower() in image_extensions:
        return "image"

    # 其他非空输入暂时视为文本
    return "text"


if __name__ == "__main__":

    user_input = input("请输入文字或图片路径：")

    result = detect_modality(user_input)

    print(f"输入类型：{result}")