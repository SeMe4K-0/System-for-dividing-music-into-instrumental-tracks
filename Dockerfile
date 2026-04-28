FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TORCH_HOME=/root/.cache/torch \
    STEMS_DEVICE=cpu \
    STEMS_CACHE_DIR=/data/cache \
    STEMS_UPLOAD_DIR=/data/uploads

# Системные зависимости: ffmpeg для аудио I/O, libsndfile для soundfile, build-tools для C-расширений
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 \
        gcc g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Сначала ставим Python-зависимости (кэшируемый слой)
COPY requirements.txt .
# Ставим CPU-only колёса torch (компактный образ, без CUDA-библиотек)
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.4.1 torchaudio==2.4.1 \
    && pip install -r requirements.txt

# Предзагрузка весов htdemucs в образ — чтобы первый запрос обрабатывался мгновенно.
# Best-effort: если у хоста сборки нет интернета или сеть нестабильна, сборка
# не падает — модель докачается на первом /separate запросе.
# Явно отключить: docker build --build-arg PREFETCH_MODEL=false .
ARG PREFETCH_MODEL=true
RUN if [ "$PREFETCH_MODEL" = "true" ]; then \
        python -c "from demucs.pretrained import get_model; get_model('htdemucs')" \
        || (rm -rf /root/.cache/torch/hub/checkpoints/*.th 2>/dev/null; \
            echo "WARN: model prefetch failed; will download at runtime on first request."); \
    fi

# Исходники копируем последними, чтобы правки кода не сбивали тяжёлые слои выше.
COPY src/ ./src/
COPY web/ ./web/
COPY scripts/ ./scripts/

RUN mkdir -p /data/cache /data/uploads

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; \
    sys.exit(0) if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3).status==200 else sys.exit(1)"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000", \
     "--timeout-keep-alive", "120", "--workers", "1"]
