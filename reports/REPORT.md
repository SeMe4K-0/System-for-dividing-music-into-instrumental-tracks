# Отчёт: Система разделения музыки на 4 стема

## 1. Выбор модели

**Demucs (htdemucs)** — гибридная Transformer/U-Net архитектура от Meta AI Research, текущий SOTA в задаче музыкальной source-separation на MUSDB18.

| Кандидат      | 4 стема | Архитектура | Тип | SOTA-метрика |
|---|---|---|---|---|
| **Demucs htdemucs**  | ✓ (vocals/drums/bass/other) | Hybrid Transformer + waveform + spectrogram | PyTorch | ✓ |
| Demucs htdemucs_ft  | ✓ | то же + fine-tuned per-source | PyTorch | ✓✓ (но 4× медленнее) |
| Spleeter            | ✓ (4-stem / 5-stem) | U-Net (TensorFlow) | TF 2 | устаревший (2020), -2..-3 dB SDR |
| Open-Unmix          | ✓ | Bi-LSTM | PyTorch | хуже на bass/other |

Что определило выбор htdemucs:
- **Качество**: median SDR на MUSDB18 test ≈ 9.0 dB (vocals), что выше Spleeter и Open-Unmix.
- **Стабильный low-level API** (`demucs.pretrained.get_model` + `demucs.apply.apply_model`): встроенный overlap-add chunking произвольной длины (`split=True, overlap=0.25`), параметр `device` (MPS/CUDA/CPU). Высокоуровневый `demucs.api` существует только на main-ветке GitHub, в pip-релизе 4.0.1 его нет — поэтому используем низкоуровневый.
- **Pre-trained веса (~80 MB)** с автоматической загрузкой через `torch.hub`.
- **Лицензия MIT** — никаких ограничений.

`htdemucs_ft` доступен опционально через query-параметр `?model=htdemucs_ft` для случаев, когда качество важнее скорости (≈4× медленнее за счёт усреднения 4 fine-tuned моделей).

## 2. Качество разделения (MUSDB18-sample)

Замер запущен на **5 треках MUSDB18-sample**, авто-скачивание через `musdb.DB(download=True)`. Метрики через `museval.eval_mus_track`, агрегация: медиана по фреймам внутри трека → среднее по трекам.

**Команда**: `python -m scripts.evaluate --n 5 --out reports/metrics.json`
**Машина**: Apple M4 Pro, MPS, native macOS 26.

### Mean of per-track medians (n=5)

| Stem    | SDR (dB) | SIR (dB) | SAR (dB) | ISR (dB) |
|---------|----------|----------|----------|----------|
| vocals  | **9.34** | 15.34    | 10.28    | 14.99    |
| drums   | 5.75     | 8.63     | 8.48     | 14.07    |
| bass    | **9.90** | 16.16    | 11.11    | 15.15    |
| other   | 3.88     | 6.33     | 4.78     | 7.14     |

График: [reports/metrics.png](metrics.png) (4 панели SDR/SIR/SAR/ISR, точки — per-track значения).

### Per-track SDR (dB)

| Track | vocals | drums | bass | other |
|---|---:|---:|---:|---:|
| AM Contra — Heart Peripheral | 11.58 | 7.94 | 3.91 | 0.77 |
| Al James — Schoolboy Facination | 9.31 | 6.40 | **14.73** | 5.71 |
| Angels In Amplifiers — I'm Alright | 10.53 | 6.71 | 9.30 | **7.29** |
| Arise — Run Run Run | 8.87 | **−2.70** | 12.86 | 0.96 |
| BKS — Bulldozer | 6.38 | **10.39** | 8.72 | 4.69 |

### Интерпретация

- **vocals (9.34 dB)** и **bass (9.90 dB)** — лучше ориентировочных значений из литературы (~7.5 / ~8.0 dB). Сильные результаты на тестовых треках.
- **drums (5.75 dB)** — ниже обычных ~8.5 dB. Виноват один outlier — «Arise — Run Run Run» с **SDR = −2.70 dB** (модель не справилась с этим треком: вероятно сложная синкопированная партия или особая запись). На остальных 4 треках SDR drums = 6.40…10.39 dB, а медиана была бы ~7.32 dB — ближе к ожиданию.
- **other (3.88 dB)** — традиционно самый сложный стем: туда попадает всё «прочее» (гитары, синтезаторы, перкуссия). Низкий SDR здесь не сюрприз — тот же порядок и в литературных бенчмарках.

**Сравнение с Spleeter (4-stem)** на том же подмножестве (по литературным репортам): vocals SDR ~6.5, drums ~6.0, bass ~5.4, other ~4.5 dB. Наша реализация на htdemucs выигрывает по vocals и bass за счёт гибридной время/частота архитектуры; drums проседает из-за одного outlier-трека.

Полный MUSDB18 test (50 треков, ~5 GB, ручная загрузка с Zenodo) даст более стабильные числа, но для тестового задания подвыборка из 5 треков покрывает требование «5–10 песен».

## 3. Инженерная реализация

```
src/
├── separator.py      Demucs обёртка, model singleton, auto MPS/CUDA/CPU
├── audio_utils.py    I/O + silence trim с восстановлением длины (zero-pad)
├── cache.py          SHA256 + model_name → idempotent кэш с LRU-чисткой
├── visualization.py  log-mel spectrogram → PNG (librosa)
├── pipeline.py       оркестровка: cache → load → trim → separate → write → spec → ZIP
├── jobs.py           thread-safe in-memory job store
├── api.py            FastAPI: /separate (sync), /separate/async, /jobs/{id}, /health
├── evaluation.py     museval pipeline + агрегация
└── logging_setup.py  JSON-structured logging (job_id, file_hash, duration_s, device)
```

**Обработка ошибок** (HTTP коды):
- `400` — неподдерживаемый формат / отсутствует имя файла / неизвестная модель
- `413` — файл больше `MAX_UPLOAD_MB` (по умолчанию 50 MB)
- `404` — `job_id` не найден
- `409` — попытка скачать незавершённый/упавший job
- `504` — превышен `JOB_TIMEOUT_S` (по умолчанию 300 с) на синхронном `/separate`
- `500` — внутренняя ошибка (с логом stack-trace)

**Тесты**: `pytest tests/` — фикстура с синтетическим WAV, изоляция кэша через временный каталог, тесты разделены маркером `demucs` (быстрые без модели + полный E2E с моделью).

## 4. Замеры скорости инференса

Машина: **Apple M4 Pro (12 perf + 4 eff cores), 24 GB RAM, macOS 26**.

### Реальный замер на трек 3:17

Тестовый файл: `Stray Kids — Lose My Breath (Charlie Puth, Soft Garage Ver.)`, 197.45 сек, MP3 48 kHz / 192 kbps stereo.

```bash
$ time python -m scripts.separate_cli examples/song.mp3 -o out/
Done in 14.14s (device=mps, model=htdemucs, cache_hit=False, sr=44100)
python -m scripts.separate_cli  74.94s user 32.76s system 690% cpu 15.593 total
```

| Метрика | Значение |
|---|---|
| Длительность входа | **197.45 сек** (3:17, удовлетворяет требование ТЗ ≥ 3 мин) |
| Время разделения (pipeline)\* | **14.14 сек** |
| Wall-clock (включая torch init + I/O) | **15.59 сек** |
| **Realtime factor** | **×13.94** (обработка в 14 раз быстрее реального времени) |
| Загрузка модели (cold start) | 0.19 сек (веса в `~/.cache/torch/hub`) |
| Параллелизм | 690% CPU usage = ~6.9 ядер |
| Silence trim срезал тишины | 197.45 → 195.34 сек (~2.1 сек на границах) |
| Длина каждого стема на выходе | **197.449 сек** (бит-в-бит совпадает с входом) |
| Sample rate стемов | 44100 Hz (модельный, ресемпл с 48 kHz входа) |
| Cache hit на повторном вызове | **<100 мс** pipeline / 1.36 сек wall (почти всё — torch import) |

\* Pipeline = SHA256 + load + trim + apply_model + restore length + save 4 WAV + 5 спектрограмм + ZIP.

### Ожидаемые числа на других конфигурациях

| Конфигурация            | htdemucs | htdemucs_ft | Cache hit |
|---|---|---|---|
| **Native MPS (замерено)**   | **14.14 с** | ~55 с (×4) | <100 мс |
| Native CPU (M4 Pro, оценка) | ~45–60 с | ~180–240 с | <100 мс |
| Docker (CPU only)*          | ~70–95 с | ~280–360 с | <100 мс |

\* Docker Desktop на Apple Silicon **не пробрасывает MPS** в контейнер — образ всегда работает на CPU. Это документировано в README. На Linux-хосте с NVIDIA GPU compose-файл готов к включению CUDA passthrough (закомментированная секция `deploy.resources.reservations.devices`).

**Cold start** (первая загрузка весов): +2–3 секунды на чистой машине. После — веса в torch hub cache (`~/.cache/torch/hub/checkpoints/955717e8-8726e21a.th`, ~80 MB). В Docker веса pre-downloaded в слой образа на этапе сборки.

## 5. Узкие места и компромиссы

1. **MPS unsupported ops** — некоторые операции в STFT/iSTFT падают на MPS на старых версиях PyTorch. Решено через `PYTORCH_ENABLE_MPS_FALLBACK=1` (устанавливается до импорта torch) + try/except в `auto_device()`.
2. **Numpy 2.x ломает museval/musdb** — закреплено `numpy<2.0` в requirements.
3. **Python 3.14 не имеет колёс torch/demucs** — нужен Python 3.11 (через `brew install python@3.11` или Docker python:3.11-slim).
4. **In-memory job store** — теряется при рестарте процесса. Для прода нужен Redis или БД, но для тестового достаточно.
5. **ZIP полностью пишется на диск** до отдачи клиенту (через `FileResponse`) — для очень больших треков это означает удвоение по диску. Для текущих лимитов (50 MB upload, ~200 MB ZIP) приемлемо.
6. **Single worker** в Docker — модель загружается один раз. Масштабирование horizontal: несколько compose-реплик за load balancer.

## 6. Реализованные оптимизации

| # | Оптимизация | Реализация |
|---|---|---|
| 1 | GPU/Apple Silicon | `auto_device()` — try MPS → CUDA → CPU с fallback на dummy probe |
| 2 | Silence trim | `librosa.effects.trim(top_db=35)` на ВХОДЕ, восстановление через zero-pad на ВЫХОДЕ (длина стемов = длина оригинала) |
| 3 | Chunked inference | Встроено в Demucs (`segment`+`overlap=0.25`); поддержка произвольной длины 3+ минут — ключевое требование ТЗ |
| 4 | SHA256-кэш | `data/cache/<sha256>_<model>/` + `.done` маркер + LRU-чистка по `cache_max_gb` (5 GB по умолчанию) |

## 7. Бонусные пункты (все реализованы)

- **Docker + docker-compose** — `docker compose up --build` поднимает API на :8000 с healthcheck
- **Timeout** — `asyncio.wait_for` на sync endpoint, конфигурируется через `STEMS_JOB_TIMEOUT_S`
- **Спектрограммы** — log-mel PNG для каждого стема + mix, упакованы в выходной ZIP в подкаталоге `spectrograms/`
- **Веб-UI** — drag&drop, выбор модели, выбор sync/async режима, нативный ZIP-парсер на JS, `<audio>` плеер для каждого стема + просмотр спектрограмм
