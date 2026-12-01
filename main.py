import json
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse, FileResponse

from app.core.config import settings
from app.core.logger import logger
from app.services.llm_service import generate_answer_stream


# 获取前端 HTML 文件的绝对路径
FRONTEND_PATH = Path(__file__).parent / "frontend" / "index.html"


# 创建 FastAPI 应用
app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG
)


# 首页：返回前端 HTML 页面
@app.get("/")
def home():
    logger.info("访问项目首页")

    return FileResponse(FRONTEND_PATH)


# 健康检查接口
@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


# SSE 流式输出接口
@app.get("/chat/stream")
async def chat_stream(prompt: str = Query(...)):

    async def event_generator():

        try:
            async for content in generate_answer_stream(prompt):

                data = json.dumps(
                    {"content": content},
                    ensure_ascii=False
                )

                yield f"data: {data}\n\n"

            yield "data: [DONE]\n\n"

        except Exception as e:

            error_data = json.dumps(
                {"error": str(e)},
                ensure_ascii=False
            )

            yield f"event: error\ndata: {error_data}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )