# Backend and frontend image. Python and every package version match the environment
# the tests and evals ran in (see requirements-docker.txt).
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1

# CPU build of PyTorch first, so no CUDA wheels are pulled in.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

COPY . .

# Model files are mounted at runtime (docker-compose.yml), not baked into the image:
#   /models/bge-m3            embedding model
#   /models/hf_cache          Hugging Face cache with BAAI/bge-reranker-base
#   /models/best_model.pth    TF-GDC weights
EXPOSE 8000 8501