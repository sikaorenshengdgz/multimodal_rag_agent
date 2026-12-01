from app.services.modality_service import detect_modality
from app.services.llava_service import analyze_image
from app.services.ocr_service import extract_text
from app.services.llm_service import build_rag_prompt, generate_answer
from app.rag.reranker import hybrid_rerank


def process_input(user_input: str, question: str = "") -> str:
    """
    统一处理文本和图片输入。
    """

    # 1. 判断输入类型
    modality = detect_modality(user_input)

    # 2. 文本分支
    if modality == "text":

        query = question if question else user_input

    # 3. 图片分支
    elif modality == "image":

        image_description = analyze_image(
            user_input,
            question if question else "请用简体中文描述这张图片。"
        )

        extracted_text = extract_text(user_input)

        query = f"""
图片内容描述：
{image_description}

图片中提取的文字：
{extracted_text if extracted_text else "没有识别到文字。"}

用户问题：
{question if question else "请分析这张图片的内容。"}
"""

    else:
        return "无法识别输入类型，请输入文字或有效的图片路径。"

    # 4. RAG 检索与重排序
    retrieved_docs = hybrid_rerank(
        query,
        top_k=3
    )

    # 5. 检查检索结果是否为空
    if not retrieved_docs:
        return "知识库中没有检索到相关资料，暂时无法根据知识库回答这个问题。"

    # 6. 构建 RAG Prompt
    prompt = build_rag_prompt(
        query,
        retrieved_docs
    )

    # 7. DeepSeek 生成回答
    answer = generate_answer(prompt)

    return answer