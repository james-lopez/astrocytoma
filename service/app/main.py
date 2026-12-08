"""CellGemma web app: a task-level API and browser UI in front of the local MLX model.

Normally started by ``./start.sh``. To work on the UI without a model::

    CELLGEMMA_BACKEND=mock CELLGEMMA_DATA_DIR=./data uvicorn service.app.main:app --reload

Interactive API docs are served at /docs.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import os
import re
import shutil
import tempfile
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

import cellgemma_kit
from cellgemma_kit import AssetStore, CellGemma, ControlProfile, SamplingConfig, make_backend
from cellgemma_kit.backends.mlx_server import SERVED_MODEL
from cellgemma_kit.constants import DECODERS, EOT_TOKEN, MODEL_ID
from cellgemma_kit.controls import list_bundled_controls
from cellgemma_kit.prompts import wrap_turn

from .config import settings
from .inference import backend_for
from .jobs import JobManager, controls_dir, load_control
from .schemas import JobRequest, PerturbationSpec, PredictRequest

log = logging.getLogger("cellgemma.service")
STATIC = Path(__file__).parent / "static"
DISCLAIMER = ("Research use only. CellGemma predictions are hypotheses that require laboratory validation "
              "and must not be used for clinical diagnosis, patient care or medical decisions.")
SAFE_FILE = re.compile(r"^[A-Za-z0-9._-]+$")

store = AssetStore.from_env()
jobs: JobManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global jobs
    settings.ensure_dirs()
    if settings.preload_assets:
        # ~100 MB of helper files; load once so the first request is fast.
        await asyncio.to_thread(_preload)
    jobs = JobManager(store, settings.data_dir)
    jobs.start()
    log.info("CellGemma web app ready (backend=%s, model server=%s, data=%s)",
             settings.backend, settings.server_url, settings.data_dir)
    yield
    await jobs.stop()


def _preload() -> None:
    store.kg_sentences()
    for name in store.controls():  # decoders that have bundled example cells (tahoe, k562)
        store.decoder(name)


app = FastAPI(
    title="CellGemma on Mac",
    version=cellgemma_kit.__version__,
    description=f"Task-level API for Google DeepMind's CellGemma ({MODEL_ID}). {DISCLAIMER}",
    lifespan=lifespan,
)


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Serve this Mac only.

    The app has no login, so it refuses requests addressed to any other host name (DNS
    rebinding) and requests that another web site's page makes from the browser.
    """
    host = urlsplit("//" + request.headers.get("host", "")).hostname
    origin = request.headers.get("origin")
    if host not in settings.allowed_hosts or (origin and urlsplit(origin).hostname not in settings.allowed_hosts):
        return JSONResponse({"detail": "This app only answers requests made on this Mac."}, status_code=403)
    return await call_next(request)


def _bad_request(exc: Exception) -> HTTPException:
    return HTTPException(status.HTTP_400_BAD_REQUEST, str(exc))


# --------------------------------------------------------------------- meta
@app.get("/healthz", include_in_schema=False)
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/info")
async def info() -> dict[str, Any]:
    return {
        "service": "cellgemma",
        "version": cellgemma_kit.__version__,
        "model": MODEL_ID,
        "mock_mode": settings.mock,
        "backend": settings.backend,
        "mlx_model": Path(os.environ["CELLGEMMA_MLX_MODEL"]).name if os.environ.get("CELLGEMMA_MLX_MODEL") else None,
        "disclaimer": DISCLAIMER,
        "defaults": {"temperature": 0.7, "top_p": 0.95, "top_k": 64},
        "limits": {
            "max_sync_replicates": settings.max_sync_replicates,
            "max_sync_tokens": settings.max_sync_tokens,
            "max_job_perturbations": settings.max_job_perturbations,
            "max_job_replicates": settings.max_job_replicates,
            "max_active_jobs": settings.max_active_jobs,
            "max_upload_mb": settings.max_upload_mb,
        },
    }


@app.get("/v1/decoders")
async def decoders() -> list[dict[str, Any]]:
    return [d.__dict__ for d in DECODERS.values()]


@app.get("/v1/controls/bundled")
async def bundled_controls() -> dict[str, Any]:
    return await asyncio.to_thread(list_bundled_controls, store)


@app.get("/v1/kg/{gene}")
async def kg_sentence(gene: str) -> dict[str, str]:
    try:
        sentence = await asyncio.to_thread(store.kg_sentence, gene)
    except KeyError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return {"gene": gene.upper(), "sentence": sentence}


# ------------------------------------------------------------------ prompts
@app.post("/v1/prompt")
def build_prompt(perturbation: PerturbationSpec, decoder: str | None = None, bundled_cell: int = 0,
                 control_id: str | None = None) -> dict[str, Any]:
    """Return the exact prompt for a perturbation, for inspection or for calling the model directly."""
    try:
        cg = CellGemma(make_backend("mock"), store=store)
        control = load_control({"decoder": decoder, "bundled_cell": bundled_cell, "control_id": control_id},
                               store)
        bundle = cg.prompt(cg.from_spec(perturbation.as_spec()), control)
    except (ValueError, KeyError, IndexError) as exc:
        raise _bad_request(exc) from exc
    return {
        "prompt": bundle.prompt,
        "wrapped_prompt": wrap_turn(bundle.prompt),
        "chat_request_example": {
            "url": f"{settings.server_url}/chat/completions",
            "body": {"model": SERVED_MODEL, "messages": [{"role": "user", "content": "<prompt>"}],
                     "temperature": 0.7, "top_p": 0.95, "top_k": 64, "max_tokens": 8192,
                     "stop": [EOT_TOKEN], "seed": 42},
        },
        "control_id": control.cell_id,
        "decoder": control.decoder,
    }


# ---------------------------------------------------------------- predict
@app.post("/v1/predict")
async def predict(req: PredictRequest) -> JSONResponse:
    """Synchronous prediction for one perturbation (small requests; use /v1/jobs for screens)."""
    s = req.sampling
    if s.replicates > settings.max_sync_replicates or s.max_new_tokens > settings.max_sync_tokens:
        raise HTTPException(
            422,
            f"Interactive predictions are limited to {settings.max_sync_replicates} replicates and "
            f"{settings.max_sync_tokens} tokens. Submit a screen (POST /v1/jobs) for larger runs.")
    try:
        control = await asyncio.to_thread(load_control, req.control.model_dump(), store)
        pert = CellGemma(make_backend("mock"), store=store).from_spec(req.perturbation.as_spec())
        sampling = SamplingConfig(temperature=s.temperature, max_new_tokens=s.max_new_tokens, seed=s.seed)
    except (ValueError, KeyError, IndexError) as exc:
        raise _bad_request(exc) from exc
    def run():
        backend = backend_for(settings)
        try:
            return CellGemma(backend, store=store).predict(pert, control, s.replicates, sampling)
        finally:
            if hasattr(backend, "close"):
                backend.close()

    try:
        result = await asyncio.to_thread(run)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from exc
    body = result.to_dict(top=req.top, include_vectors=req.include_vectors)
    body["readouts"] = {}
    for g in req.readout_genes:
        try:
            body["readouts"][g.upper()] = result.readout(g)
        except ValueError:
            body["readouts"][g.upper()] = None
    body["mock_mode"] = settings.mock
    body["disclaimer"] = DISCLAIMER
    return JSONResponse(body)


# ----------------------------------------------------------------- controls
@app.get("/v1/controls")
def list_controls() -> list[dict[str, Any]]:
    out = []
    for path in sorted(controls_dir().glob("*.json")):
        data = json.loads(path.read_text())
        out.append({"control_id": path.stem, "decoder": data["decoder"], "cell_id": data.get("cell_id"),
                    "metadata": data.get("metadata", {})})
    return out


@app.post("/v1/controls", status_code=201)
def upload_control_json(profile: dict[str, Any]) -> dict[str, Any]:
    """Store a control profile produced by ``cellgemma preprocess`` / ``ControlProfile.to_dict()``."""
    try:
        cp = ControlProfile.from_dict(profile, store)
    except (KeyError, ValueError, TypeError) as exc:
        raise _bad_request(exc) from exc
    return _save_control(cp)


@app.post("/v1/controls/h5ad", status_code=201)
async def upload_control_h5ad(
    file: UploadFile = File(..., description=".h5ad with RAW counts"),
    decoder: str = Form(...),
    control_key: str | None = Form(None),
    control_values: str | None = Form(None, description="Comma-separated values, e.g. DMSO"),
    layer: str | None = Form(None),
    gene_symbol_column: str | None = Form(None),
    mode: str = Form("pool"),
    max_profiles: int = Form(10),
) -> dict[str, Any]:
    """Build control profile(s) from an uploaded .h5ad of raw counts (pseudobulk + normalize + log1p)."""
    from cellgemma_kit.preprocess import profiles_from_anndata

    if settings.max_upload_mb <= 0:
        raise HTTPException(403, "File uploads are disabled (CELLGEMMA_MAX_UPLOAD_MB=0).")
    tmp_dir = Path(tempfile.mkdtemp(dir=settings.data_dir / "uploads"))
    tmp = tmp_dir / "upload.h5ad"
    limit = settings.max_upload_mb * 1024 * 1024
    size = 0
    try:
        with open(tmp, "wb") as fh:
            while chunk := await file.read(8 * 1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                        f"Upload exceeds {settings.max_upload_mb} MB. Preprocess locally with "
                                        "`cellgemma preprocess` and POST the JSON profile instead.")
                fh.write(chunk)
        values = [v.strip() for v in control_values.split(",")] if control_values else None
        profiles = await asyncio.to_thread(
            profiles_from_anndata, tmp, decoder, control_key=control_key, control_values=values, layer=layer,
            gene_symbol_column=gene_symbol_column, mode=mode, max_profiles=max_profiles, store=store,
            id_prefix=Path(file.filename or "upload").stem[:40])
    except HTTPException:
        raise
    except (ValueError, KeyError) as exc:
        raise _bad_request(exc) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)  # the raw upload is never kept
    saved = [_save_control(p) for p in profiles]
    return {"profiles": saved}


@app.delete("/v1/controls/{control_id}", status_code=204)
async def delete_control(control_id: str) -> Response:
    path = controls_dir() / f"{Path(control_id).name}.json"
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such control profile")
    path.unlink()
    return Response(status_code=204)


def _save_control(cp: ControlProfile) -> dict[str, Any]:
    control_id = "ctl_" + uuid.uuid4().hex[:12]
    cp.save(controls_dir() / f"{control_id}.json")
    return {"control_id": control_id, "decoder": cp.decoder, "cell_id": cp.cell_id, "metadata": cp.metadata}


# --------------------------------------------------------------------- jobs
@app.post("/v1/jobs", status_code=202)
async def submit_job(req: JobRequest) -> dict[str, Any]:
    return await _submit(req)


@app.post("/v1/jobs/csv", status_code=202)
async def submit_job_csv(
    file: UploadFile = File(..., description="CSV: id,type,name,smiles,concentration,unit,genes,text"),
    name: str = Form("screen"),
    decoder: str | None = Form(None),
    bundled_cell: int = Form(0),
    control_id: str | None = Form(None),
    replicates: int = Form(5),
    max_new_tokens: int = Form(1024),
    temperature: float = Form(0.7),
    seed: int | None = Form(None),
    readout_genes: str = Form("", description="Space- or comma-separated gene symbols"),
) -> dict[str, Any]:
    limit = 8 * 1024 * 1024
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, "CSV upload exceeds 8 MiB.")
    rows = []
    try:
        for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True):
            if len(rows) >= settings.max_job_perturbations:
                raise HTTPException(422, "Too many CSV rows.")
            if None in r:
                raise ValueError("CSV row has more values than headers.")
            rows.append({k.strip().lower(): (v or "").strip() for k, v in r.items() if k})
    except (ValueError, csv.Error) as exc:
        raise HTTPException(400, "Invalid UTF-8 CSV.") from exc
    try:
        perts = [PerturbationSpec(**{k: v for k, v in r.items() if v != "" and k in PerturbationSpec.model_fields})
                 for r in rows]
        req = JobRequest(name=name, perturbations=perts,
                         control={"decoder": decoder, "bundled_cell": bundled_cell, "control_id": control_id or None},
                         sampling={"replicates": replicates, "max_new_tokens": max_new_tokens,
                                   "temperature": temperature, "seed": seed},
                         readout_genes=re.split(r"[\s,;]+", readout_genes.strip()) if readout_genes.strip() else [])
    except Exception as exc:  # pydantic validation errors
        raise _bad_request(exc) from exc
    return await _submit(req)


async def _submit(req: JobRequest) -> dict[str, Any]:
    assert jobs is not None
    if len(req.perturbations) > settings.max_job_perturbations:
        raise HTTPException(422, f"At most {settings.max_job_perturbations} perturbations per job.")
    if req.sampling.replicates > settings.max_job_replicates:
        raise HTTPException(422, f"At most {settings.max_job_replicates} replicates per job.")
    payload = req.model_dump()
    payload["perturbations"] = [p.as_spec() for p in req.perturbations]
    # Validate everything up front so mistakes fail now, not an hour into the job.
    try:
        cg = CellGemma(make_backend("mock"), store=store)
        control = await asyncio.to_thread(load_control, payload["control"], store)
        perts = [cg.from_spec(p) for p in payload["perturbations"]]
        ids = [p.id for p in perts]
        if len(set(ids)) != len(ids):
            raise ValueError("Perturbation ids must be unique (set an explicit 'id' for repeated drugs/doses).")
        payload["control"]["decoder"] = control.decoder
        gene_set = set(control.genes)
        missing = [g for g in req.readout_genes if g not in gene_set]
        if missing:
            raise ValueError(f"Readout genes not in the {control.decoder} gene list: {missing}")
    except (ValueError, KeyError, IndexError) as exc:
        raise _bad_request(exc) from exc
    # No await between checking the limit and enqueueing on this single-process service.
    if jobs.active_count() >= settings.max_active_jobs:
        raise HTTPException(429, f"There are already {settings.max_active_jobs} queued or running screens.")
    job_id = jobs.submit(req.name, payload, len(perts))
    return {"id": job_id, "status": "queued", "n_total": len(perts), "status_url": f"/v1/jobs/{job_id}"}


@app.get("/v1/jobs")
async def list_jobs() -> list[dict[str, Any]]:
    assert jobs is not None
    return jobs.list()


@app.get("/v1/jobs/{job_id}")
async def job_status(job_id: str) -> dict[str, Any]:
    assert jobs is not None
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "No such job")
    return job


@app.get("/v1/jobs/{job_id}/summary")
def job_summary(job_id: str, limit: int = 200) -> dict[str, Any]:
    assert jobs is not None
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "No such job")
    path = jobs.job_dir(job_id) / ("summary.csv" if job["status"] == "completed" else "rows.jsonl")
    if not path.exists():
        return {"job": job, "rows": []}
    if path.suffix == ".csv":
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
    else:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {"job": job, "rows": rows[:limit], "n_rows": len(rows)}


class _ZipSink:
    """Non-seekable ZIP destination drained after each block."""

    def __init__(self):
        self.buffer = bytearray()

    def write(self, data):
        self.buffer.extend(data)
        return len(data)

    def flush(self):
        pass

    def drain(self):
        data = bytes(self.buffer)
        self.buffer.clear()
        return data


def _stream_vectors(directory: Path):
    # StreamingResponse advances a synchronous iterator in a worker thread.
    sink = _ZipSink()
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_STORED) as archive:
        for path in sorted(directory.glob("*.npz")):
            with path.open("rb") as src, archive.open(f"vectors/{path.name}", "w", force_zip64=True) as dst:
                while block := src.read(256 * 1024):
                    dst.write(block)
                    yield sink.drain()
    yield sink.drain()  # includes the ZIP central directory


@app.get("/v1/jobs/{job_id}/files/{name}")
async def job_file(job_id: str, name: str):
    assert jobs is not None
    if not jobs.get(job_id):
        raise HTTPException(404, "No such job")
    job_dir = jobs.job_dir(job_id)
    if name == "vectors.zip":
        vec = job_dir / "vectors"
        if not vec.exists():
            raise HTTPException(404, "No vectors saved")
        return StreamingResponse(_stream_vectors(vec), media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{job_id}_vectors.zip"'})
    if not SAFE_FILE.match(name) or not (job_dir / name).is_file():
        raise HTTPException(404, "No such file")
    return FileResponse(job_dir / name, filename=f"{job_id}_{name}")


@app.post("/v1/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    assert jobs is not None
    if not jobs.cancel(job_id):
        raise HTTPException(409, "Job is not queued or running")
    return {"id": job_id, "status": "cancelling"}


@app.post("/v1/jobs/{job_id}/resume", status_code=202)
async def resume_job(job_id: str) -> dict[str, Any]:
    assert jobs is not None
    if jobs.active_count() >= settings.max_active_jobs:
        raise HTTPException(429, "Too many active jobs")
    if not jobs.resume(job_id):
        raise HTTPException(409, "Only interrupted, failed or cancelled jobs can be resumed")
    return {"id": job_id, "status": "queued"}


# ---------------------------------------------------------------- web UI
app.mount("/", StaticFiles(directory=STATIC, html=True), name="ui")
