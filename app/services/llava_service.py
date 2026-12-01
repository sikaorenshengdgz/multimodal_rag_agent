import ollama
from pathlib import Path


# =====================================
# 1. 配置 LLaVA 模型
# =====================================

MODEL_NAME = "llava"


# =====================================
# 2. 调用 LLaVA 理解图片
# =====================================

def analyze_image(image_path: str, question: str):

    image = Path(image_path)

    # 检查图片是否存在
    if not image.exists():
        raise FileNotFoundError(f"图片不存在：{image_path}")

    # 调用 LLaVA
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": question,
                "images": [str(image)]
            }
        ]
    )

    return response.message.content


# =====================================
# 3. 测试 LLaVA 图片理解
# =====================================

if __name__ == "__main__":

    print("========== LLaVA 图片理解测试 ==========")

    image_path = input("请输入图片完整路径：")

    question = "请详细描述这张图片中的内容。"

    print("\n正在调用 LLaVA，请稍等...\n")

    result = analyze_image(image_path, question)

    print("========== 图片理解结果 ==========")
    print(result)