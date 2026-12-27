FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

ARG TORCH_CPU_VERSION=2.9.1+cpu

# torch/sentence-transformers need libgomp at runtime; ca-certificates is
# required for the first Hugging Face model download.
RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir uv

# Install locked third-party dependencies in a cache-friendly layer.
COPY pyproject.toml uv.lock README.md ./
RUN set -eux; \
    no_gpu_packages="--no-install-package torch \
      --no-install-package cuda-bindings \
      --no-install-package cuda-pathfinder \
      --no-install-package cuda-toolkit \
      --no-install-package nvidia-cublas \
      --no-install-package nvidia-cuda-cupti \
      --no-install-package nvidia-cuda-nvrtc \
      --no-install-package nvidia-cuda-runtime \
      --no-install-package nvidia-cudnn-cu13 \
      --no-install-package nvidia-cufft \
      --no-install-package nvidia-cufile \
      --no-install-package nvidia-curand \
      --no-install-package nvidia-cusolver \
      --no-install-package nvidia-cusparse \
      --no-install-package nvidia-cusparselt-cu13 \
      --no-install-package nvidia-nccl-cu13 \
      --no-install-package nvidia-nvjitlink \
      --no-install-package nvidia-nvshmem-cu13 \
      --no-install-package nvidia-nvtx \
      --no-install-package triton"; \
    uv sync --frozen --no-dev --no-install-project ${no_gpu_packages}; \
    uv pip install \
      --python /app/.venv/bin/python \
      --default-index https://pypi.org/simple \
      --index https://download.pytorch.org/whl/cpu \
      --index-strategy unsafe-best-match \
      --no-deps "torch==${TORCH_CPU_VERSION}"

# Scoring uses a separate lock and interpreter so it cannot upgrade the API's dependencies.
COPY eval_runtime/pyproject.toml eval_runtime/uv.lock ./eval_runtime/
RUN uv sync --project eval_runtime --frozen --no-dev --no-install-project --python /usr/local/bin/python
COPY eval_runtime/score.py ./eval_runtime/
COPY mediZJ ./mediZJ
# Keep seed documents outside the Milvus runtime volume. The latter is a
# named Docker volume because Milvus Lite is unreliable on Docker Desktop
# host bind mounts.
COPY mediZJ/knowledge/data/documents /opt/medicalmind/seed-documents
COPY mediZJ/knowledge/data/documents ./mediZJ/eval/corpus/
COPY scripts ./scripts
COPY .claude/skills ./.claude/skills

# Install the local project after its source is available.
RUN uv pip install --python /app/.venv/bin/python --no-deps . \
    && chmod +x /app/scripts/docker-entrypoint.sh

ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH="/app"
ENV KNOWLEDGE_DOCUMENTS_DIR="/opt/medicalmind/seed-documents"

EXPOSE 8000

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
CMD ["python", "mediZJ/api_main.py", "--host", "0.0.0.0", "--port", "8000"]
