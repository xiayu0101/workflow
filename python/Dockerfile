# WF 轻量 Node 工作流框架 —— 一键部署镜像（构建上下文为仓库根目录）
#   docker build -f python/Dockerfile -t wf-workflow .
# 或直接：cd python && ./deploy.sh
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    WF_CV_THREADS=1

WORKDIR /app/python

# opencv-python-headless 的 manylinux wheel 自带 FFmpeg / libpng / OpenBLAS 等，
# python:3.13-slim 的 glibc + libstdc++ 已足够，无需 apt 安装额外系统库。
# 换 pip 源：docker compose build --build-arg PIP_INDEX_URL=https://pypi.org/simple
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
COPY python/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt -i "${PIP_INDEX_URL}"

# Python 后端源码 + 共享前端
COPY python/ /app/python/
COPY frontend/ /app/frontend/

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/pipelines', timeout=3)" || exit 1

# 容器内必须监听 0.0.0.0（run.py 默认 127.0.0.1 只在容器内部可见）
CMD ["python", "run.py", "--host", "0.0.0.0", "--port", "8000"]
