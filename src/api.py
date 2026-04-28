"""FastAPI-приложение: гибридные sync/async эндпоинты разделения + health + статика веб-UI."""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import audio_utils, pipeline
from .config import settings
from .jobs import store
from .logging_setup import get_logger
from .separator import auto_device, get_separator


log = get_logger(__name__)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Предзагружаем модель, чтобы первый запрос обрабатывался быстро."""
    settings.ensure_dirs()
    device = auto_device(settings.device)
    log.info("startup", extra={"device": device, "model": settings.model_name})
    try:
        get_separator(model_name=settings.model_name, device=device)
    except Exception as e:
        log.exception("model_preload_failed")
    yield


app = FastAPI(
    title="Stem Separation API",
    description="4-stem music source separation (vocals/drums/bass/other) using Demucs.",
    version="0.1.0",
    lifespan=lifespan,
)


def _validate_upload(file: UploadFile) -> None:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    try:
        audio_utils.validate_extension(file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _save_upload(file: UploadFile) -> Path:
    """Сохраняет загруженный файл на диск с проверкой MAX_UPLOAD_MB без буферизации всего тела в памяти."""
    suffix = Path(file.filename or "upload").suffix.lower()
    dest = settings.upload_dir / f"{int(time.time() * 1000)}_{file.filename}"
    max_bytes = settings.max_upload_mb * 1024 * 1024
    written = 0
    with dest.open("wb") as out:
        while chunk := file.file.read(1 << 20):
            written += len(chunk)
            if written > max_bytes:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Max {settings.max_upload_mb} MB.",
                )
            out.write(chunk)
    return dest


def _validate_model(model: str) -> str:
    if model not in settings.allowed_models:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{model}'. Allowed: {list(settings.allowed_models)}",
        )
    return model


@app.get("/health")
def health() -> dict:
    device = auto_device(settings.device)
    sep = None
    try:
        sep = get_separator(model_name=settings.model_name, device=device)
    except Exception:
        pass
    return {
        "status": "ok",
        "device": device,
        "model": settings.model_name,
        "model_loaded": sep is not None,
        "max_upload_mb": settings.max_upload_mb,
        "job_timeout_s": settings.job_timeout_s,
    }


@app.post("/separate")
async def separate_sync(
    file: UploadFile = File(...),
    model: str = Query(default=None, description="htdemucs (default) or htdemucs_ft"),
):
    """Синхронно разделяет загруженный трек и возвращает ZIP с 4 WAV + спектрограммами."""
    _validate_upload(file)
    model_name = _validate_model(model or settings.model_name)
    upload_path = _save_upload(file)

    try:
        try:
            result = await asyncio.wait_for(
                run_in_threadpool(pipeline.run, upload_path, model_name),
                timeout=settings.job_timeout_s,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=f"Processing exceeded timeout of {settings.job_timeout_s}s. "
                f"Use /separate/async for long tracks.",
            )
        return FileResponse(
            path=result.zip_path,
            filename="stems.zip",
            media_type="application/zip",
            headers={
                "X-Cache-Hit": str(result.cache_hit).lower(),
                "X-Duration-S": f"{result.duration_s:.3f}",
                "X-Device": result.device,
                "X-Model": result.model,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        log.exception("separation_failed")
        raise HTTPException(status_code=500, detail=f"Separation failed: {e}")
    finally:
        upload_path.unlink(missing_ok=True)


def _run_job(job_id: str, upload_path: Path, model_name: str) -> None:
    """Фоновый раннер — кладёт результат в job-store."""
    store.update(job_id, status="running", started_at=time.time())
    try:
        result = pipeline.run(upload_path, model_name=model_name, job_id=job_id)
        store.update(
            job_id,
            status="done",
            finished_at=time.time(),
            result_path=result.zip_path,
        )
    except Exception as e:
        log.exception("async_job_failed", extra={"job_id": job_id})
        store.update(job_id, status="failed", error=str(e), finished_at=time.time())
    finally:
        upload_path.unlink(missing_ok=True)


@app.post("/separate/async")
async def separate_async(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    model: str = Query(default=None),
):
    """Ставит задачу в очередь для асинхронной обработки. Опрос статуса — GET /jobs/{id}."""
    _validate_upload(file)
    model_name = _validate_model(model or settings.model_name)
    upload_path = _save_upload(file)
    job = store.create(model=model_name)
    background.add_task(_run_job, job.id, upload_path, model_name)
    return JSONResponse({"job_id": job.id, "status_url": f"/jobs/{job.id}"})


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    return job.to_dict()


@app.get("/jobs/{job_id}/download")
def download_job(job_id: str):
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Unknown job_id")
    if job.status != "done" or job.result_path is None:
        raise HTTPException(status_code=409, detail=f"Job not ready (status={job.status})")
    return FileResponse(
        path=job.result_path,
        filename="stems.zip",
        media_type="application/zip",
    )


# Монтируем статику веб-UI на /. Должно идти ПОСЛЕ всех API-роутов, чтобы те имели приоритет.
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
