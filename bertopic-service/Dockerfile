# BERTopic clustering sidecar.
#
# The image is deliberately NOT `pip install bertopic`. That pulls
# sentence-transformers, which pulls torch, which on Linux pulls ~1.2 GB of CUDA
# runtime libraries — for a backend this service never loads, because embeddings
# arrive in the request. `--no-deps` plus an explicit list keeps the image around
# 700 MB instead of ~2.4 GB. See requirements.txt for why each entry is there.
#
# numba compiles LLVM at import time on first use, so the first clustering request
# in a fresh container takes ~2 minutes wall-clock. Subsequent requests are fast.
# That is startup cost, not a hang — `HEALTHCHECK` below probes /health, which
# does not touch numba, so the container reports healthy before the first job.

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# hdbscan builds from source (Cython + a C++ toolchain); scikit-learn and numpy
# may too depending on whether a wheel matches the platform. Kept in a single
# layer and removed afterwards so the compilers do not ship in the final image.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /service

# Paths are prefixed with `bertopic-service/` because Railway builds from the
# repository root, not from this directory — the repo is a BERTopic fork and the
# service lives in a subdirectory. `railway.json` at the root points the builder
# at this file.
COPY bertopic-service/requirements.txt .

# bertopic without its dependency resolution, then everything it actually needs.
# The two `requires ... not installed` warnings pip prints are expected:
# sentence-transformers (torch) and, historically, plotly — the latter is now in
# requirements.txt, the former never will be.
RUN pip install --no-deps bertopic==0.17.4 \
    && pip install -r requirements.txt

# Remove the compiler toolchain now that the wheels are built. Done as a separate
# layer so the removal does not invalidate the pip layer above on rebuild.
RUN apt-get purge -y --auto-remove build-essential \
    && rm -rf /root/.cache /tmp/*

COPY bertopic-service/app.py bertopic-service/clusterer.py ./

# Non-root. The service reads nothing from disk and writes nothing.
RUN useradd --create-home --uid 10001 service \
    && chown -R service:service /service
USER service

EXPOSE 8000

# No --workers >1: each worker would compile numba independently, multiplying both
# memory and the cold-start cost. Clustering is CPU-bound and serialised per
# workspace anyway (the app enforces one active run per organization), so a single
# worker is the right shape.
#
# `$PORT` rather than a fixed 8000: Railway injects PORT and routes traffic to it,
# and a mismatch fails silently — the container starts, the proxy cannot reach it,
# and the deploy looks healthy while every request 502s. The 8000 default keeps
# `docker run` working without the variable set.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os,urllib.request,sys; port=os.environ.get('PORT','8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4).status == 200 else 1)"

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
