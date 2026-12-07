# PathoTrust v3 — production image (FastAPI + Streamlit)
# Build context: the repo root (this Dockerfile lives next to
# production/, medtrust/, conformal/, inference_perf/,
# shift_detection/ and trust_engine_v3/).
#
# The v3 models (377 MB) are downloaded from the public Hugging Face
# repo at BUILD time and baked into the image, so the container
# starts instantly with no download at runtime. If you would rather
# keep the image small, delete the RUN snapshot_download line below:
# the service will then download the models on first start instead
# (config.py resolver falls back to Hugging Face).

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='abdo7800/pathotrust-v3', allow_patterns=['production/artifacts/heads.joblib', 'production/artifacts/refs.npz', 'production/artifacts/manifest.json'], local_dir='.')"

EXPOSE 8000 8501

# NOTE: `python -m production.app` binds 127.0.0.1, which is NOT
# reachable from outside a container. The factory form below binds
# 0.0.0.0 and is the documented way to run the API (see app.py).
CMD ["uvicorn", "production.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
