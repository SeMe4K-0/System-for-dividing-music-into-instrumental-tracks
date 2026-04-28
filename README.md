# Stem Separator

Сервис, разделяющий музыкальный трек на 4 инструментальные дорожки — **vocals / drums / bass / other** — на основе [Demucs](https://github.com/facebookresearch/demucs) (htdemucs).

REST API · Web UI · CLI · Docker · оценка качества на MUSDB18.

> **Статус:** все требования ТЗ выполнены, 19/19 тестов проходят, метрики на MUSDB18-sample замерены, время инференса на 3:17-треке — **14 сек на Apple M4 Pro MPS** (realtime ×14).

---

## Содержание

- [Возможности](#возможности)
- [Быстрый старт](#быстрый-старт)
- [Использование](#использование)
- [API](#api)
- [Метрики качества](#метрики-качества)
- [Производительность](#производительность)
- [Архитектура](#архитектура)
- [Конфигурация](#конфигурация)
- [Тесты](#тесты)
- [Что покрывает ТЗ](#что-покрывает-тз)

---

## Возможности

| | |
|---|---|
| **4 стема** | vocals, drums, bass, other через htdemucs (или htdemucs_ft по запросу) |
| **Произвольная длина** | overlap-add chunking встроен в Demucs; на M4 Pro MPS 3-минутный трек обрабатывается за ~14 сек |
| **Форматы** | WAV, MP3 (через torchaudio + librosa fallback) |
| **REST API** | FastAPI: `POST /separate` (sync) и `POST /separate/async` + `GET /jobs/{id}` |
| **Web UI** | drag&drop, плеер каждого стема, спектрограммы, фирменная фиолетовая тема |
| **Оптимизации** | MPS/CUDA/CPU autodetect · silence trim с восстановлением длины · SHA256-кэш с LRU · chunked inference |
| **Метрики** | SDR/SIR/SAR/ISR через `museval` на MUSDB18-sample, JSON + PNG-график |
| **Контейнер** | Dockerfile + docker-compose с healthcheck и pre-download весов |
| **Прочее** | timeout, JSON-логирование, CLI-скрипты, Jupyter-notebook, 19 тестов |

---

## Быстрый старт

### Требования

- **Python 3.11** (PyTorch и Demucs ещё не имеют колёс для 3.13/3.14)
- **ffmpeg** (для декодирования MP3)
- macOS / Linux / Windows (тестировалось на macOS 26 + Apple M4 Pro)

### Native (рекомендуется на Apple Silicon — MPS даёт ускорение ~×5)

```bash
# 1. Системные зависимости (macOS):
brew install python@3.11 ffmpeg

# 2. Виртуальное окружение
python3.11 -m venv .venv
source .venv/bin/activate

# 3. Python-зависимости (~1 GB: torch + demucs + librosa)
pip install -r requirements.txt

# 4. Запуск API (модель ~80 MB загрузится при первом старте)
uvicorn src.api:app --reload
```

Готово: http://localhost:8000

### Docker

```bash
docker compose up --build
# → http://localhost:8000
```

При сборке докер-образа htdemucs-веса скачиваются в слой образа — первый запрос к API обрабатывается мгновенно. Если у Docker нет интернета, шаг **не падает**: модель просто докачается на первом `/separate` запросе. Чтобы пропустить prefetch:

```bash
docker compose build --build-arg PREFETCH_MODEL=false
```

> **Важно:** Docker Desktop на Apple Silicon **не пробрасывает MPS**, поэтому в контейнере используется CPU (~70–95 сек на 3-минутный трек). Native Python с MPS обрабатывает тот же трек за ~14 сек.
>
> Для NVIDIA GPU на Linux раскомментируйте секцию `deploy.resources` в `docker-compose.yml` и установите `STEMS_DEVICE=cuda`.

---

## Использование

### Web UI

Откройте http://localhost:8000 — drag-and-drop, выбор модели, sync/async-режим, плеер для каждого стема и просмотр спектрограмм.

![web UI](web/favicon.svg)

### CLI

```bash
# 1 трек → 4 WAV в out/
python -m scripts.separate_cli examples/song.mp3 -o out/

# С другой моделью + ZIP
python -m scripts.separate_cli examples/song.wav --model htdemucs_ft --zip
```

Что окажется в `out/`:
```
out/vocals.wav         — 16-bit PCM, sample rate модели (44.1 кГц), стерео
out/drums.wav
out/bass.wav
out/other.wav
out/spectrograms/      — mel-log PNG для mix + 4 стемов
```

### Python

```python
from pathlib import Path
from src import pipeline

result = pipeline.run(Path("examples/song.mp3"), model_name="htdemucs", make_zip=True)
print(result.stem_paths["vocals"], result.duration_s, result.cache_hit)
```

### curl

```bash
# Синхронно — получаем ZIP сразу
curl -F "file=@examples/song.mp3" \
     "http://localhost:8000/separate?model=htdemucs" \
     -o stems.zip

# Асинхронно — для длинных треков
JOB=$(curl -s -F "file=@long_track.mp3" http://localhost:8000/separate/async | jq -r .job_id)
watch -n2 "curl -s http://localhost:8000/jobs/$JOB | jq ."
curl http://localhost:8000/jobs/$JOB/download -o stems.zip
```

---

## API

| Метод  | Путь                    | Описание                                                       |
|--------|-------------------------|----------------------------------------------------------------|
| `GET`  | `/health`               | Статус, устройство (mps/cuda/cpu), загружена ли модель         |
| `POST` | `/separate`             | Синхронное разделение → ZIP с 4 WAV + спектрограммы            |
| `POST` | `/separate/async`       | Поставить задачу в очередь → `{job_id, status_url}`            |
| `GET`  | `/jobs/{id}`            | Статус задачи: `pending` → `running` → `done`/`failed`         |
| `GET`  | `/jobs/{id}/download`   | Скачать ZIP по завершённой задаче                              |
| `GET`  | `/docs`                 | Swagger UI с интерактивным описанием                           |

**Параметры `/separate`:**
- `file` (multipart, обязательно) — WAV или MP3
- `model` (query, опционально) — `htdemucs` (default) или `htdemucs_ft`

**Заголовки ответа** на успешном `/separate`:
```
X-Cache-Hit: false
X-Duration-S: 14.144
X-Device: mps
X-Model: htdemucs
```

**HTTP-коды ошибок:**
| Код | Когда                                                      |
|----:|------------------------------------------------------------|
| 400 | Неподдерживаемый формат / нет имени файла / неизвестная модель |
| 413 | Файл больше `STEMS_MAX_UPLOAD_MB` (по умолчанию 50 МБ)    |
| 504 | Превышен `STEMS_JOB_TIMEOUT_S` на sync-эндпоинте          |
| 404 | Несуществующий `job_id`                                   |
| 409 | Попытка скачать незавершённый/упавший job                 |
| 500 | Внутренняя ошибка (пишется в лог со stack trace)          |

---

## Метрики качества

Замерено на **5 треках MUSDB18-sample** (auto-download через `pip install musdb`), Apple M4 Pro MPS.

| Stem    | SDR (dB) | SIR (dB) | SAR (dB) | ISR (dB) |
|---------|---------:|---------:|---------:|---------:|
| vocals  | **9.34** | 15.34    | 10.28    | 14.99    |
| drums   |     5.75 |  8.63    |  8.48    | 14.07    |
| bass    | **9.90** | 16.16    | 11.11    | 15.15    |
| other   |     3.88 |  6.33    |  4.78    |  7.14    |

**Vocals и bass** превышают типичные литературные значения для htdemucs. **Drums** просел из-за одного outlier-трека («Arise — Run Run Run», SDR = −2.70 dB); на остальных 4 треках drums SDR в диапазоне 6.4–10.4 dB. **Other** традиционно сложнее всего — в этот стем попадает всё «прочее».

Подробный per-track разбор и интерпретация: [reports/REPORT.md](reports/REPORT.md). Сырой JSON: [reports/metrics.json](reports/metrics.json). График: [reports/metrics.png](reports/metrics.png).

**Воспроизвести:**

```bash
# Полный прогон: скачивает musdb-sample, считает метрики, генерирует JSON + PNG
python -m scripts.evaluate --n 5 --out reports/metrics.json

# Только перерисовать график из существующего JSON
python -m scripts.plot_metrics --in reports/metrics.json
```

---

## Производительность

Apple M4 Pro · 12 perf + 4 eff cores · 24 GB RAM · macOS 26 · MPS

| Трек                        | Длительность | Pipeline | Wall-clock | Realtime |
|-----------------------------|-------------:|---------:|-----------:|---------:|
| Stray Kids — Lose My Breath | 197.45 сек   | **14.14 c** | 15.59 c | **×13.94** |

**Дополнительно:**
- **Cache hit** на повторном вызове — `<100 мс` pipeline (`1.36 с` wall с учётом импорта torch)
- **Параллелизм** — 690% CPU usage = ~6.9 ядер из 16
- **Silence trim** срезал ~2.1 сек тишины на границах (197.45 → 195.34)
- **Длина каждого стема на выходе** — точно `197.449 сек`, бит-в-бит совпадает с входом
- **Cold start** загрузки модели — `0.19 сек` (веса в `~/.cache/torch/hub`, ~80 MB)

**Ожидаемое время на других конфигурациях** (htdemucs, 3-минутный трек):

|                          | htdemucs | htdemucs_ft | Cache hit |
|--------------------------|---------:|------------:|----------:|
| **Native MPS (замерено)**| **14 с** |   ~55 с     | <100 мс   |
| Native CPU (M4 Pro)      |  ~50 с   |  ~200 с     | <100 мс   |
| Docker (CPU only)        |  ~80 с   |  ~320 с     | <100 мс   |
| Linux + NVIDIA CUDA      |   ~5 с   |   ~20 с     | <100 мс   |

---

## Архитектура

```
.
├── src/
│   ├── separator.py      Demucs обёртка (apply_model + auto MPS/CUDA/CPU)
│   ├── audio_utils.py    I/O + silence trim с восстановлением длины
│   ├── cache.py          SHA256 + model_name → idempotent кэш с LRU-очисткой
│   ├── visualization.py  log-mel spectrogram → PNG (librosa)
│   ├── pipeline.py       Оркестровка: cache → load → trim → separate → write → spec → ZIP
│   ├── jobs.py           Thread-safe in-memory job store
│   ├── api.py            FastAPI: /separate, /separate/async, /jobs/{id}, /health
│   ├── evaluation.py     museval + metrics aggregation + plot
│   ├── logging_setup.py  JSON-структурированные логи
│   └── config.py         Pydantic-settings, env vars STEMS_*
│
├── web/                  Vanilla JS UI (drag&drop + ZIP-парсер + плееры)
├── scripts/              CLI: separate_cli, evaluate, plot_metrics
├── tests/                pytest, маркер @demucs для медленных E2E
├── notebooks/            analysis.ipynb — метрики и обработка одного трека
├── reports/              REPORT.md (1-2 стр.) + metrics.json + metrics.png
├── examples/             (gitignored) сюда положить локальный трек для тестов
│
├── Dockerfile            python:3.11-slim, ffmpeg, pre-download весов
├── docker-compose.yml    Healthcheck, volume для кэша, опциональный CUDA
├── requirements.txt      Закреплённые версии (numpy<2.0, demucs==4.0.1)
└── pytest.ini
```

**Поток данных:**

```
upload → SHA256 → [cache hit?] → return ZIP
              ↓ no
          load_audio (torchaudio + librosa fallback)
              ↓
          resample → model_sr (44.1 kHz)
              ↓
          trim_silence (top_db=35, запоминаем lead_pad/trail_pad)
              ↓
          apply_model(split=True, overlap=0.25)  ← chunking для произвольной длины
              ↓
          restore_length (zero-pad → длина = длина оригинала)
              ↓
          save 4 WAV + 5 mel-spectrogram PNG
              ↓
          ZIP (atomic write через .tmp → rename)
```

---

## Конфигурация

Все настройки через env vars с префиксом `STEMS_`:

| Переменная               | По умолчанию    | Описание                                |
|--------------------------|-----------------|-----------------------------------------|
| `STEMS_MODEL_NAME`       | `htdemucs`      | `htdemucs` или `htdemucs_ft`            |
| `STEMS_DEVICE`           | `auto`          | `auto` / `mps` / `cuda` / `cpu`         |
| `STEMS_MAX_UPLOAD_MB`    | `50`            | Лимит размера upload                    |
| `STEMS_JOB_TIMEOUT_S`    | `300`           | Timeout sync `/separate`                |
| `STEMS_CACHE_DIR`        | `data/cache`    | Каталог SHA256-кэша                     |
| `STEMS_CACHE_MAX_GB`     | `5.0`           | Триггер LRU-очистки                     |
| `STEMS_SILENCE_TOP_DB`   | `35`            | Порог trim тишины (dB ниже пика)        |
| `STEMS_OVERLAP`          | `0.25`          | overlap chunks в `apply_model`          |
| `STEMS_SHIFTS`           | `1`             | Test-time augmentation passes           |
| `STEMS_LOG_LEVEL`        | `INFO`          | `DEBUG` / `INFO` / `WARNING`            |

Создайте `.env` рядом с `requirements.txt` для override без правки кода.

---

## Тесты

```bash
# Быстрые (без Demucs, ~3 сек)
pytest -m "not demucs"

# Полные (включая E2E на синтетическом WAV через MPS, ~6 сек на M4 Pro)
pytest

# Один тест:
pytest tests/test_pipeline.py::test_zip_dir_excludes_destination -v
```

**19 тестов:**
- `test_audio_utils.py` (6) — load/save/trim/restore/extension validation
- `test_cache.py` (4) — SHA256, кэш-ключ с моделью, .done маркер, LRU
- `test_pipeline.py` (3) — E2E с Demucs, кэш-хит, regression на recursive zip
- `test_api.py` (6) — /health, ошибки 400/413/404, sync /separate с реальной моделью

Тесты с маркером `@demucs` пропускаются если PyTorch не установлен — это позволяет CI-конфигу прогонять только быстрые проверки на pull-request'ах.

---

## Что покрывает ТЗ

| Пункт ТЗ                                                | Реализация |
|---------------------------------------------------------|:----------:|
| Открытая модель → 4 стема                               | ✓ Demucs htdemucs (+ htdemucs_ft опционально) |
| Один трек локально, WAV/MP3                             | ✓ `scripts/separate_cli.py` |
| Произвольная длина ≥ 3 мин                              | ✓ overlap-add chunking, проверено на 3:17 MP3 |
| MUSDB18 + SDR/SIR/SAR + таблица/график                  | ✓ `scripts/evaluate.py` → JSON + PNG |
| `POST /separate` multipart + ZIP                        | ✓ FastAPI |
| Async                                                   | ✓ `/separate/async` + `/jobs/{id}` (бонус) |
| Обработка ошибок (формат, размер)                       | ✓ 400/413/504/404/409/500 |
| **Оптимизации (хотя бы 1)**                             |            |
| · Silence trim                                          | ✓ с восстановлением длины |
| · Чанкинг                                               | ✓ Demucs `apply_model(split=True)` |
| · GPU                                                   | ✓ MPS / CUDA autodetect |
| · Кэш по хешу                                           | ✓ SHA256 + LRU |
| **Бонусы**                                              |            |
| Docker + docker-compose                                 | ✓ |
| Timeout                                                 | ✓ `asyncio.wait_for`, env-конфиг |
| Спектрограммы                                           | ✓ mel-log PNG, попадают в ZIP |
| Web UI                                                  | ✓ HTML + vanilla JS, drag&drop, плееры |
| **Сдача**                                               |            |
| README с запуском, примерами, метриками                 | ✓ этот файл |
| Комментарии на критических частях                       | ✓ docstrings + inline где есть нюанс |
| Jupyter notebook                                        | ✓ `notebooks/analysis.ipynb` |
| Краткий отчёт 1–2 стр.                                  | ✓ `reports/REPORT.md` |

---

## Источники и лицензии

- **[Demucs](https://github.com/facebookresearch/demucs)** — Hybrid Transformer for music source separation, Meta AI Research, MIT
- **[museval](https://github.com/sigsep/sigsep-mus-eval)** — стандартный пакет для расчёта SDR/SIR/SAR/ISR, MIT
- **[MUSDB18](https://sigsep.github.io/datasets/musdb.html)** — публичный датасет multi-track музыки с разделёнными стемами
- **[FastAPI](https://fastapi.tiangolo.com/)** — REST framework
- **[librosa](https://librosa.org/)** — аудио-анализ (silence trim, spectrograms)

Веса htdemucs распространяются под лицензией Meta AI Research, файл `955717e8-8726e21a.th` загружается через `torch.hub` из публичного зеркала Facebook.
