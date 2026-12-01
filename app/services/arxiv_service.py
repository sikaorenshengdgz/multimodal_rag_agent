import requests
import feedparser
import logging

logger = logging.getLogger(__name__)

# arXiv 官方 API 地址
ARXIV_API_URL = "https://export.arxiv.org/api/query"


def search_arxiv(keyword: str, max_results: int = 5):

    # 1. 检查关键词
    if not keyword.strip():
        raise ValueError("搜索关键词不能为空")

    logger.info(f"开始搜索 arXiv：{keyword}")

    # 2. 设置搜索参数
    params = {
        "search_query": f"all:{keyword}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending"
    }

    # 3. 发送网络请求
    response = requests.get(
        ARXIV_API_URL,
        params=params,
        timeout=30,
        headers={
            "User-Agent": "multimodal-rag-agent/0.1"
        }
    )

    response.raise_for_status()

    # 4. 解析返回的 XML 数据
    feed = feedparser.parse(response.content)

    # 5. 提取论文信息
    papers = []

    for entry in feed.entries:

        paper = {
            "title": entry.title.replace("\n", " ").strip(),

            "authors": [
                author.name for author in entry.authors
            ],

            "summary": entry.summary.strip(),

            "published": entry.published,

            "arxiv_url": entry.id,

            "pdf_url": next(
                (
                    link.href
                    for link in entry.links
                    if link.get("title") == "pdf"
                ),
                entry.id.replace("/abs/", "/pdf/")
            )
        }

        papers.append(paper)

    logger.info(f"搜索完成，共找到 {len(papers)} 篇论文")

    return papers