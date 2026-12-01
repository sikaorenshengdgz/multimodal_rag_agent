import logging
import os
from logging.handlers import RotatingFileHandler


# 创建日志文件夹
os.makedirs("logs", exist_ok=True)

# 创建 Logger
logger = logging.getLogger("rag_agent")
logger.setLevel(logging.INFO)

# 设置日志格式
formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - %(message)s"
)

# 控制台输出
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

# 文件输出
file_handler = RotatingFileHandler(
    "logs/app.log",
    maxBytes=5 * 1024 * 1024,
    backupCount=3,
    encoding="utf-8"
)
file_handler.setFormatter(formatter)

# 添加处理器
logger.addHandler(console_handler)
logger.addHandler(file_handler)