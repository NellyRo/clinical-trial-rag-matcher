# End-to-end run: download -> parse -> retrieval + evaluation -> tests (CPU only)
# Override with --build-arg BASE_IMAGE=... to use a registry mirror.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    HF_HOME=/app/data/hf_cache \
    HF_HUB_DISABLE_PROGRESS_BARS=1

# faiss-cpu needs the OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch wheel keeps the image small (no CUDA libraries)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
    && pip install -r requirements.txt

COPY src/ src/
COPY tests/ tests/
COPY benchmark/ benchmark/
COPY reports/trial_manifest.json reports/trial_manifest.json
COPY README.md .

# Keep outputs by mounting the reports directory:
#   docker run --rm -v "$PWD/reports:/app/reports" clinical-trial-rag-matcher
# The pinned trial manifest is baked into the image, so the mount is optional.
CMD ["sh", "-c", "set -e; \
python src/download_data.py && \
python src/parse_trials.py && \
python src/matcher.py && \
python -m pytest -v"]
