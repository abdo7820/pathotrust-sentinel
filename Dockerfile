# PathoTrust v3 — production image (FastAPI + Streamlit + React UI)
# Build context: the repo root (this Dockerfile lives next to
# production/, medtrust/, conformal/, inference_perf/,
# shift_detection/ and trust_engine_v3/).
#
# The v3 models (377 MB) and the medtrust package are downloaded from
# the public Hugging Face repo at BUILD time and baked into the image,
# so the container starts instantly with no download at runtime — and
# the image never depends on medtrust/ being committed in this repo
# (the service unpickles medtrust.classifier from heads.joblib, so a
# missing medtrust/ used to crash the container on startup with
# "No module named 'medtrust'"). If you would rather keep the image
# small, delete the RUN snapshot_download line below: the service will
# then download the models on first start instead (config.py resolver
# falls back to Hugging Face) — but medtrust/ must then be in the repo.
#
# The React frontend is built in the node stage and copied into the
# runtime image as frontend/dist (never commit a prebuilt dist/).

FROM node:22-slim AS frontend
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
COPY --from=frontend /build/frontend/dist ./frontend/dist

RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='abdo7800/pathotrust-v3', allow_patterns=['production/artifacts/heads.joblib', 'production/artifacts/refs.npz', 'production/artifacts/manifest.json', 'medtrust/*.py'], local_dir='.')"

EXPOSE 8000 8501

# NOTE: `python -m production.app` binds 127.0.0.1, which is NOT
# reachable from outside a container. The factory form below binds
# 0.0.0.0 and is the documented way to run the API (see app.py).
# Hosts such as Railway pass the port to listen on in $PORT; 8000 is the
# fallback for local runs. `sh -c` is needed to expand the variable.
CMD ["sh", "-c", "exec uvicorn production.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
