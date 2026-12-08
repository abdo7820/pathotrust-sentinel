# Image -> Phikon-v2 embedding. Build context: the repo root.
# Needs about 3 GB of RAM. Phikon-v2: Owkin non-commercial licence.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY embedder/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
ENV HF_HOME=/app/hf
RUN python -c "from transformers import AutoImageProcessor, AutoModel; AutoImageProcessor.from_pretrained('owkin/phikon-v2'); AutoModel.from_pretrained('owkin/phikon-v2')"
COPY embedder/ embedder/
CMD ["sh", "-c", "exec uvicorn embedder.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
