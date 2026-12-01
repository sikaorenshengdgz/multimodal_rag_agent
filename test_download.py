from app.services.arxiv_service import search_arxiv
from app.services.paper_download import download_paper


# 第一步：搜索论文
papers = search_arxiv("RAG", max_results=3)

print(f"找到 {len(papers)} 篇论文")


# 第二步：下载第一篇论文
if papers:

    paper = papers[0]

    file_path = download_paper(paper)

    print("\n论文下载完成！")
    print("保存位置：", file_path)