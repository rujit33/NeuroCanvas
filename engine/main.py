"""VisualML engine — FastAPI + WebSocket backend (PyTorch).

Run:  uvicorn main:app --reload --port 8000
View expects this at http://localhost:8000
"""
from __future__ import annotations

import asyncio
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from api_errors import validation_error_response as _validation_error_response
from datasets import DATA_DIR, list_uploads
from exporter import generate_notebook, generate_python, notebook_to_json
from graph import Graph, canon, validate_dynamic
from model_builder import validate_pipeline
from trainer import (
    MAX_ACTIVE_JOBS,
    active_job_count,
    create_job,
    job_summary,
    jobs,
    list_jobs,
    start_training,
    subscribers,
)

app = FastAPI(title="VisualML Engine", version="0.1.0")

ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()] or ["https://neuro-canvas-front.vercel.app", "http://localhost:5173", "http://127.0.0.1:5173"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


from researchify.router import researchify_router

app.include_router(researchify_router, prefix="/api/researchify")


class TrainRequest(BaseModel):
    graph: Graph
    epochs: int = Field(default=5, ge=1, le=100)
    save_format: str = Field(default="pt")   # pt | pth | pkl
    save_mode: str = Field(default="weights_only")  # weights_only | full


class ExportRequest(BaseModel):
    graph: Graph
    epochs: int = 5


@app.get("/api/health")
def health():
    return {"ok": True, "service": "visualml-engine"}



@app.post("/api/validate")
def validate(graph: Graph):
    try:
        res = validate_pipeline(graph.nodes, graph.edges)
    except ValueError as e:
        return _validation_error_response(e)
    cfg, specs = res["cfg"], res["specs"]
    return {
        "ok": True,
        "order": [f"{canon(n.type)}({n.id})" for n in res["order"]],
        "params": res["total_params"],
        "config": cfg,
        "shapes": [{k: s[k] for k in ("id", "kind", "in", "out") if k in s
                     } | {"num_params": s.get("num_params", 0)} for s in specs],
        "warnings": res["warnings"],
    }


@app.post("/api/train")
async def start_train(req: TrainRequest):
    try:
        validate_pipeline(req.graph.nodes, req.graph.edges)
    except ValueError as e:
        return _validation_error_response(e)
    fmt = req.save_format.lower().lstrip(".")
    if fmt not in ("pt", "pth", "pkl"):
        raise HTTPException(400, "save_format must be pt | pth | pkl")
    if req.save_mode not in ("weights_only", "full"):
        raise HTTPException(400, "save_mode must be weights_only | full")
    if active_job_count() >= MAX_ACTIVE_JOBS:
        raise HTTPException(
            429, f"too many trainings in flight (limit {MAX_ACTIVE_JOBS}) — retry shortly")
    job_id = create_job(req.graph.model_dump(), req.epochs, fmt, req.save_mode)
    start_training(job_id)  # keeps a reference so the task is not GC'd mid-run
    return {"job_id": job_id, **job_summary(job_id)}


@app.get("/api/jobs")
def all_jobs():
    return {"jobs": list_jobs()}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    return job_summary(job_id)


@app.websocket("/ws/jobs/{job_id}")
async def job_ws(ws: WebSocket, job_id: str):
    await ws.accept()
    if job_id not in jobs:
        await ws.send_json({"type": "error", "error": "unknown job"})
        await ws.close()
        return
    q: asyncio.Queue = asyncio.Queue(maxsize=200)
    subscribers.setdefault(job_id, set()).add(q)
    # replay history so late joiners see everything
    j = jobs[job_id]
    await ws.send_json({"type": "init", "job": job_summary(job_id)})
    try:
        while True:
            try:
                msg = await asyncio.wait_for(q.get(), timeout=20)
                await ws.send_json(msg)
                if msg.get("status") in ("done", "error") and msg.get("type") == "progress":
                    pass
            except asyncio.TimeoutError:
                await ws.send_json({"type": "ping", "job": job_summary(job_id)})
                if jobs[job_id]["status"] in ("done", "error"):
                    await ws.send_json({"type": "final", "job": job_summary(job_id)})
                    break
    except WebSocketDisconnect:
        pass
    finally:
        subscribers.get(job_id, set()).discard(q)


@app.get("/api/download/{job_id}")
def download(job_id: str, background: BackgroundTasks):
    if job_id not in jobs:
        raise HTTPException(404, "unknown job")
    path = jobs[job_id].get("save_path")
    if not path or not Path(path).exists():
        raise HTTPException(404, "model not ready yet")
    background.add_task(_cleanup_job_artifact, path)
    return FileResponse(path, filename=Path(path).name, background=background)


def _cleanup_job_artifact(path: str):
    # ponytail: best-effort delete so trained artifacts don't accumulate
    try:
        os.unlink(path)
    except OSError:
        pass
    try:
        os.rmdir(str(Path(path).parent))
    except OSError:
        pass


@app.post("/api/export/python")
def export_python(req: ExportRequest, background: BackgroundTasks, as_file: bool = True):
    try:
        validate_dynamic(req.graph)
    except ValueError as e:
        raise HTTPException(400, str(e))
    try:
        code = generate_python(req.graph.nodes, req.graph.edges, req.epochs)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if as_file:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".py")
        try:
            tmp.write(code.encode("utf-8"))
        finally:
            tmp.close()
        background.add_task(os.unlink, tmp.name)
        return FileResponse(tmp.name, filename="model.py", media_type="text/x-python", background=background)
    return PlainTextResponse(code)


@app.post("/api/export/notebook")
def export_notebook(req: ExportRequest, background: BackgroundTasks):
    try:
        validate_dynamic(req.graph)
    except ValueError as e:
        raise HTTPException(400, str(e))
    try:
        nb = generate_notebook(req.graph.nodes, req.graph.edges, req.epochs)
    except ValueError as e:
        raise HTTPException(400, str(e))
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".ipynb")
    try:
        tmp.write(notebook_to_json(nb).encode("utf-8"))
    finally:
        tmp.close()
    background.add_task(os.unlink, tmp.name)
    return FileResponse(tmp.name, filename="model.ipynb", background=background)


MAX_UPLOAD_BYTES = 200 * 1024 * 1024        # compressed zip on the wire
MAX_EXTRACTED_BYTES = 1024 * 1024 * 1024    # uncompressed, guards zip bombs
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9_-]+")


def _safe_upload_name(raw: str) -> str:
    """One path segment, alphanumerics only — `target` is client-supplied."""
    name = _UNSAFE_NAME.sub("-", Path(str(raw)).name).strip("-.")[:64]
    return name or "data"


@app.post("/api/upload")
async def upload_dataset(file: UploadFile, target: Optional[str] = None):
    """Upload a zip of <class>/*.png images; returns extracted server path for the input node."""
    uploads_root = (DATA_DIR / "uploads").resolve()
    uploads_root.mkdir(parents=True, exist_ok=True)
    dest_dir = (uploads_root / _safe_upload_name(target or Path(file.filename or "data").stem))
    # belt and braces: the name is already sanitised, but never write outside uploads/
    if not dest_dir.resolve().is_relative_to(uploads_root):
        raise HTTPException(400, "invalid upload target")
    dest_dir.mkdir(parents=True, exist_ok=True)

    tmp_file = tempfile.NamedTemporaryFile(
        delete=False, dir=str(uploads_root), suffix=".zip.tmp")
    tmp = Path(tmp_file.name)
    try:
        written = 0
        while chunk := await file.read(1024 * 1024):
            written += len(chunk)
            if written > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    413, f"upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
            tmp_file.write(chunk)
        tmp_file.close()
        with zipfile.ZipFile(tmp) as z:
            if sum(max(i.file_size, 0) for i in z.infolist()) > MAX_EXTRACTED_BYTES:
                raise HTTPException(
                    413, f"archive expands beyond "
                         f"{MAX_EXTRACTED_BYTES // (1024 * 1024)} MB")
            # ZipFile.extractall already strips absolute paths and `..` members
            z.extractall(dest_dir)
    except zipfile.BadZipFile:
        # do not leave an empty directory behind for a rejected upload
        if not any(dest_dir.iterdir()):
            dest_dir.rmdir()
        raise HTTPException(400, "file must be a .zip of class folders")
    finally:
        tmp_file.close()
        tmp.unlink(missing_ok=True)
    return {"path": str(dest_dir.resolve()), "uploads": list_uploads()}


@app.get("/api/uploads")
def uploads():
    return {"uploads": list_uploads(), "hint": "paste one of these paths into the input node's dataset_path"}





if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)
