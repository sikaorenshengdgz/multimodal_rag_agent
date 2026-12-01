from app.services.arxiv_service import search_arxiv


# 搜索 RAG 相关论文
papers = search_arxiv("RAG", max_results=5)


print(f"\n共找到 {len(papers)} 篇论文\n")

for index, paper in enumerate(papers, 1):

    print("=" * 60)

    print(f"论文编号：{index}")

    print(f"标题：{paper['title']}")

    print(f"作者：{', '.join(paper['authors'])}")

    print(f"发布时间：{paper['published']}")

    print(f"摘要：{paper['summary'][:300]}")

    print(f"论文地址：{paper['arxiv_url']}")

    print(f"PDF 地址：{paper['pdf_url']}")

    print()