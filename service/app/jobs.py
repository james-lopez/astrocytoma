"""Screen jobs: a small SQLite-backed queue with one in-process worker.

Jobs are persisted in SQLite and results are written to disk as each perturbation
finishes. MLX generates one sample at a time, so screens run one after another. Jobs
that were queued or running when the app stopped become ``interrupted``; resume them
from the Screens tab or with ``POST /v1/jobs/{id}/resume`` (finished perturbations are
kept).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from cellgemma_kit import CellGemma, ControlProfile, SamplingConfig
from cellgemma_kit.screen import run_screen

from .config import settings
from .inference import backend_for

log = logging.getLogger("cellgemma.jobs")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, name TEXT, status TEXT NOT NULL,
  created_at TEXT, started_at TEXT, finished_at TEXT,
  n_total INTEGER, n_done INTEGER DEFAULT 0, error TEXT, params TEXT
);
"""

ACTIVE = ("queued", "running")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class JobManager:
    def __init__(self, store, data_dir: Path) -> None:
        self.store = store  # the app's cellgemma_kit AssetStore
        self.jobs_dir = data_dir / "jobs"
        self.db_path = data_dir / "jobs.sqlite3"
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        self._queue: asyncio.Queue[tuple[str, object]] = asyncio.Queue()
        self._tickets: dict[str, object] = {}
        self._payloads: dict[str, dict[str, Any]] = {}
        self._cancel: set[str] = set()
        self._workers: list[asyncio.Task] = []
        self._mark_interrupted()

    # ----------------------------------------------------------------- db
    def _exec(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._db.execute(sql, args)
            self._db.commit()
            return cur.fetchall()

    def _mark_interrupted(self) -> None:
        self._exec("UPDATE jobs SET status='interrupted', error='The app was stopped; resume the screen to continue.' "
                   "WHERE status IN ('queued','running')")

    def get(self, job_id: str) -> dict[str, Any] | None:
        rows = self._exec("SELECT * FROM jobs WHERE id=?", (job_id,))
        return self._row(rows[0]) if rows else None

    def list(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._exec("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,))
        return [self._row(r) for r in rows]

    def active_count(self) -> int:
        return self._exec("SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')")[0]["n"]

    def _row(self, r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["params"] = json.loads(d.get("params") or "{}")
        job_dir = self.jobs_dir / d["id"]
        d["files"] = sorted(p.name for p in job_dir.iterdir() if p.is_file()) if job_dir.exists() else []
        return d

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    # ------------------------------------------------------------- submit
    def submit(self, name: str, payload: dict[str, Any], n_total: int) -> str:
        job_id = "job_" + uuid.uuid4().hex[:16]
        job_dir = self.job_dir(job_id)
        job_dir.mkdir(parents=True)
        (job_dir / "request.json").write_text(json.dumps(payload, indent=2))
        params = {k: payload[k] for k in ("control", "sampling", "readout_genes") if k in payload}
        self._exec("INSERT INTO jobs (id, name, status, created_at, n_total, params) VALUES (?,?,?,?,?,?)",
                   (job_id, name, "queued", _now(), n_total, json.dumps(params)))
        self._enqueue(job_id, payload)
        return job_id

    def resume(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job["status"] not in ("interrupted", "failed", "cancelled"):
            return False
        payload = json.loads((self.job_dir(job_id) / "request.json").read_text())
        self._exec("UPDATE jobs SET status='queued', error=NULL, finished_at=NULL WHERE id=?", (job_id,))
        self._enqueue(job_id, payload)
        return True

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id)
        if not job or job["status"] not in ACTIVE:
            return False
        self._cancel.add(job_id)
        if job["status"] == "queued":
            self._exec("UPDATE jobs SET status='cancelled', finished_at=? WHERE id=?", (_now(), job_id))
            self._forget(job_id)
        return True

    def _enqueue(self, job_id: str, payload: dict[str, Any]) -> None:
        self._payloads[job_id] = payload
        self._cancel.discard(job_id)
        ticket = self._tickets[job_id] = object()
        self._queue.put_nowait((job_id, ticket))

    def _forget(self, job_id: str) -> None:
        self._tickets.pop(job_id, None)
        self._payloads.pop(job_id, None)
        self._cancel.discard(job_id)

    # ------------------------------------------------------------- workers
    def start(self, n_workers: int = 1) -> None:
        for i in range(n_workers):
            self._workers.append(asyncio.create_task(self._worker(i)))

    async def stop(self) -> None:
        for t in self._workers:
            t.cancel()

    async def _worker(self, index: int) -> None:
        while True:
            job_id, ticket = await self._queue.get()
            try:
                if self._tickets.get(job_id) is not ticket:
                    continue
                self._exec("UPDATE jobs SET status='running', started_at=COALESCE(started_at, ?) WHERE id=?",
                           (_now(), job_id))
                await asyncio.to_thread(self._run, job_id)
            except Exception:  # pragma: no cover - logged and recorded on the job
                log.exception("job %s crashed", job_id)
            finally:
                if self._tickets.get(job_id) is ticket:
                    self._forget(job_id)
                self._queue.task_done()

    def _run(self, job_id: str) -> None:
        payload = self._payloads[job_id]
        backend = None
        try:
            backend = backend_for(settings)
            cg = CellGemma(backend, store=self.store)
            control = load_control(payload["control"], self.store)
            perts = [cg.from_spec(p) for p in payload["perturbations"]]
            s = payload["sampling"]
            sampling = SamplingConfig(temperature=s["temperature"], max_new_tokens=s["max_new_tokens"], seed=s.get("seed"))

            def progress(done: int, total: int) -> None:
                self._exec("UPDATE jobs SET n_done=? WHERE id=?", (done, job_id))

            run_screen(cg, perts, control, self.job_dir(job_id), replicates=s["replicates"], sampling=sampling,
                       readout_genes=payload.get("readout_genes", []), chunk_size=settings.job_chunk_size,
                       save_vectors=payload.get("save_vectors", True), progress=progress,
                       should_stop=lambda: job_id in self._cancel,
                       extra_provenance={"service_job_id": job_id})
            final = "cancelled" if job_id in self._cancel else "completed"
            self._exec("UPDATE jobs SET status=?, finished_at=? WHERE id=?", (final, _now(), job_id))
        except Exception as exc:
            log.exception("job %s failed", job_id)
            self._exec("UPDATE jobs SET status='failed', error=?, finished_at=? WHERE id=?",
                       (str(exc)[:2000], _now(), job_id))
        finally:
            if hasattr(backend, "close"):
                backend.close()


# ----------------------------------------------------------------- controls
def controls_dir() -> Path:
    d = settings.data_dir / "controls"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_control(ref: dict[str, Any], store) -> ControlProfile:
    if ref.get("control_id"):
        cid = Path(ref["control_id"]).name  # no path traversal
        path = controls_dir() / f"{cid}.json"
        if not path.exists():
            raise ValueError(f"Unknown control_id {cid!r}")
        return ControlProfile.load(path, store, decoder=ref.get("decoder"))
    from cellgemma_kit.controls import bundled_control

    decoder = "tahoe" if ref.get("decoder") is None else ref["decoder"]
    return bundled_control(store, decoder, int(ref.get("bundled_cell") or 0))
