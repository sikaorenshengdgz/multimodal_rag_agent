import requests
import re
from pathlib import Path


# PDF 保存目录
PAPER_DIR = Path("data/papers")


def download_paper(paper):

    # 创建存储目录
    PAPER_DIR.mkdir(parents=True, exist_ok=True)

    # 获取论文地址
    pdf_url = paper["pdf_url"]
    arxiv_url = paper["arxiv_url"]

    # 从论文地址中提取 arXiv ID
    arxiv_id = arxiv_url.split("/abs/")[-1]

    # 清理文件名中的特殊字符
    arxiv_id = re.sub(r"[^a-zA-Z0-9._-]", "_", arxiv_id)

    # 设置 PDF 保存路径
    file_path = PAPER_DIR / f"{arxiv_id}.pdf"

    # 如果已经下载过，就不重复下载
    if file_path.exists():
        print(f"论文已经存在：{file_path}")
        return file_path

    print(f"开始下载：{paper['title']}")

    # 发送下载请求
    response = requests.get(
        pdf_url,
        stream=True,
        timeout=60
    )

    response.raise_for_status()

    # 保存 PDF
    with open(file_path, "wb") as f:

        for chunk in response.iter_content(chunk_size=8192):

            if chunk:
                f.write(chunk)

    print(f"下载成功：{file_path}")

    return file_path