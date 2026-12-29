"""Lightweight SQLite persistence for local AI Dental Platform backend.

Stores:
- reviews: versioned doctor review / annotation snapshots per (case_id, module)
- jobs: pipeline task execution log (import Kaggle ZIP, extract Stage 2 ROIs, future Stage 2 inference)
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "dental_local.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DentalLocalDB:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    id TEXT PRIMARY KEY,
                    case_id TEXT NOT NULL,
                    module TEXT NOT NULL DEFAULT 'real_cbct',
                    version INTEGER NOT NULL,
                    schema_version INTEGER NOT NULL DEFAULT 1,
                    ai_inference INTEGER NOT NULL DEFAULT 0,
                    review_complete INTEGER NOT NULL DEFAULT 0,
                    has_unresolved INTEGER NOT NULL DEFAULT 0,
                    annotation_count INTEGER NOT NULL DEFAULT 0,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_reviews_case_mod ON reviews(case_id, module, version DESC);

                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_type TEXT NOT NULL,
                    case_id TEXT,
                    status TEXT NOT NULL,
                    summary_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
                CREATE TABLE IF NOT EXISTS case_settings (
                    case_id TEXT PRIMARY KEY, display_name TEXT, deleted_at TEXT
                );
                CREATE TABLE IF NOT EXISTS job_controls (
                    job_id TEXT PRIMARY KEY,
                    command TEXT NOT NULL DEFAULT 'run'
                );
                """
            )

    def case_settings(self):
        with self._connect() as conn:
            return {r['case_id']:dict(r) for r in conn.execute('SELECT * FROM case_settings')}

    def change_case(self, case, action, title):
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            raw=case.removeprefix('AI_')
            if conn.execute("SELECT 1 FROM jobs WHERE case_id IN (?,?) AND status IN ('running','paused','pausing','cancelling')",(raw,case)).fetchone():
                raise ValueError('Ca đang xử lý. Chờ hoàn tất hoặc hủy tiến trình trước.')
            conn.execute('INSERT OR IGNORE INTO case_settings(case_id) VALUES(?)',(case,))
            if action=='rename':
                conn.execute('UPDATE case_settings SET display_name=? WHERE case_id=?',(title,case))
            else:
                conn.execute('UPDATE case_settings SET deleted_at=? WHERE case_id=?',(_utc_now() if action=='delete' else None,case))

    def save_review(self, case_id: str, payload: Dict[str, Any], module: str = "real_cbct") -> Dict[str, Any]:
        now = _utc_now()
        rev_id = str(uuid.uuid4())
        schema_v = int(payload.get("schema_version") or 1)
        ai_inf = 1 if payload.get("ai_inference") else 0
        rev_complete = 1 if payload.get("review_complete") else 0
        has_unres = 1 if payload.get("has_unresolved") else 0
        anns = payload.get("annotations") if isinstance(payload.get("annotations"), list) else payload.get("findings")
        ann_count = len(anns) if isinstance(anns, list) else 0

        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM reviews WHERE case_id = ? AND module = ?",
                (case_id, module),
            ).fetchone()
            next_v = int(row["max_v"]) + 1
            stored_payload = dict(payload)
            stored_payload["server_version"] = next_v
            stored_payload["server_saved_at"] = now
            conn.execute(
                """
                INSERT INTO reviews (
                    id, case_id, module, version, schema_version,
                    ai_inference, review_complete, has_unresolved,
                    annotation_count, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rev_id, case_id, module, next_v, schema_v,
                    ai_inf, rev_complete, has_unres, ann_count,
                    json.dumps(stored_payload, ensure_ascii=False), now,
                ),
            )

        return {
            "id": rev_id,
            "case_id": case_id,
            "module": module,
            "version": next_v,
            "annotation_count": ann_count,
            "created_at": now,
            "payload": stored_payload,
        }

    def list_reviews(self, case_id: str, module: str = "real_cbct", limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, case_id, module, version, schema_version, ai_inference,
                       review_complete, has_unresolved, annotation_count, payload_json, created_at
                FROM reviews
                WHERE case_id = ? AND module = ?
                ORDER BY version DESC
                LIMIT ?
                """,
                (case_id, module, int(limit)),
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "case_id": r["case_id"],
                    "module": r["module"],
                    "version": int(r["version"]),
                    "schema_version": int(r["schema_version"]),
                    "ai_inference": bool(r["ai_inference"]),
                    "review_complete": bool(r["review_complete"]),
                    "has_unresolved": bool(r["has_unresolved"]),
                    "annotation_count": int(r["annotation_count"]),
                    "created_at": r["created_at"],
                    "payload": json.loads(r["payload_json"]),
                }
            )
        return out

    def review_counts_by_case(self, module: str = "real_cbct") -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT case_id, COUNT(*) AS versions, MAX(version) AS latest_version, MAX(created_at) AS last_saved_at
                FROM reviews
                WHERE module = ?
                GROUP BY case_id
                """,
                (module,),
            ).fetchall()
        return {
            r["case_id"]: {
                "versions": int(r["versions"]),
                "latest_version": int(r["latest_version"]),
                "last_saved_at": r["last_saved_at"],
            }
            for r in rows
        }

    def create_job(self, job_type: str, case_id: Optional[str] = None) -> str:
        jid = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO jobs (job_id, job_type, case_id, status, created_at) VALUES (?, ?, ?, ?, ?)",
                (jid, job_type, case_id, "running", now),
            )
        return jid

    def reserve_gpu_job(self, case_id: str, *, require_idle_intake=False) -> tuple[str, bool]:
        """Cross-thread/process reservation: one active job per case, no list limit."""
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            if require_idle_intake and conn.execute(
                "SELECT 1 FROM jobs WHERE case_id=? AND job_type='upload_ct_to_3d' AND status='running'",
                (case_id,),
            ).fetchone():
                raise ValueError('Ca đang nhập phim. Hãy chờ hoàn tất bước đó.')
            existing = conn.execute(
                "SELECT job_id FROM jobs WHERE job_type='full_3d_gpu_inference' AND case_id=? AND status IN ('running','paused','pausing','cancelling') LIMIT 1",
                (case_id,),
            ).fetchone()
            if existing:
                return existing['job_id'], True
            jid = str(uuid.uuid4())
            conn.execute('INSERT INTO jobs (job_id,job_type,case_id,status,created_at) VALUES (?,?,?,?,?)',
                         (jid, 'full_3d_gpu_inference', case_id, 'running', _utc_now()))
            return jid, False

    def saved_kaggle_import(self, case_id, kernel_ref, origin_job_id):
        """Return the latest already imported version of this notebook for this case."""
        with self._connect() as conn:
            return conn.execute(
                """SELECT job_id, summary_json FROM jobs
                   WHERE case_id=? AND status='succeeded'
                     AND (json_extract(summary_json,'$.kernel_ref')=?
                          OR json_extract(summary_json,'$.source_job_id')=?)
                     AND json_extract(summary_json,'$.source_version') IS NOT NULL
                   ORDER BY json_extract(summary_json,'$.source_version') DESC LIMIT 1""",
                (case_id, kernel_ref, origin_job_id),
            ).fetchone()

    def reserve_intake_job(self, case_id: str) -> str | None:
        """Do not overwrite an input while it is uploading or being segmented."""
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            if conn.execute("SELECT 1 FROM case_settings WHERE case_id IN (?,?) AND deleted_at IS NOT NULL",(case_id,'AI_'+case_id)).fetchone():
                return None
            busy = conn.execute(
                "SELECT 1 FROM jobs WHERE case_id=? AND status IN ('running','paused','pausing','cancelling') AND job_type IN ('upload_ct_to_3d','full_3d_gpu_inference') LIMIT 1",
                (case_id,),
            ).fetchone()
            if busy:
                return None
            jid = str(uuid.uuid4())
            conn.execute('INSERT INTO jobs (job_id,job_type,case_id,status,created_at) VALUES (?,?,?,?,?)',
                         (jid, 'upload_ct_to_3d', case_id, 'running', _utc_now()))
            return jid

    def update_job_progress(self, job_id: str, *, summary: Dict[str, Any]) -> bool:
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            previous=conn.execute('SELECT summary_json,status FROM jobs WHERE job_id=?',(job_id,)).fetchone()
            if previous and summary.get('stage')=='staging_3d_viewer' and previous['status']!='running':
                return False
            merged=json.loads(previous['summary_json'] or '{}') if previous else {}
            if summary.get('stage') != merged.get('stage'):
                merged['stage_started_at']=_utc_now()
            merged.update(summary)
            merged['updated_at']=_utc_now()
            conn.execute(
                "UPDATE jobs SET summary_json = ? WHERE job_id = ? AND status NOT IN ('cancelled','succeeded','failed')",
                (json.dumps(merged, ensure_ascii=False), job_id),
            )

            return True

    def job_command(self, job_id: str) -> str:
        with self._connect() as conn:
            row=conn.execute('SELECT command FROM job_controls WHERE job_id=?',(job_id,)).fetchone()
        return row['command'] if row else 'run'

    def control_job(self, job_id: str, command: str) -> bool:
        from job_control import cancelled_summary
        allowed={'run':('paused','pausing'),'pause':('running',),'cancel':('running','paused','pausing','cancelling')}
        with self._connect() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row=conn.execute('SELECT * FROM jobs WHERE job_id=?',(job_id,)).fetchone()
            if not row or row['job_type']!='full_3d_gpu_inference' or row['status'] not in allowed.get(command,()):
                return False
            summary=json.loads(row['summary_json'] or '{}')
            if summary.get('stage')=='staging_3d_viewer':
                return False
            conn.execute('INSERT INTO job_controls(job_id,command) VALUES(?,?) ON CONFLICT(job_id) DO UPDATE SET command=excluded.command',(job_id,command))
            if command=='cancel':
                payload=cancelled_summary({'summary':summary})
                conn.execute("UPDATE jobs SET status='cancelled',summary_json=?,finished_at=? WHERE job_id=?",
                             (json.dumps(payload,ensure_ascii=False),_utc_now(),job_id))
            else:
                conn.execute("UPDATE jobs SET status=? WHERE job_id=?",('running' if command=='run' else 'pausing',job_id))
            return True

    def set_job_paused(self, job_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET status='paused' WHERE job_id=? AND status='pausing'",(job_id,))

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT job_id, job_type, case_id, status, summary_json, error, created_at, finished_at "
                "FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if not r:
            return None
        return {
            "job_id": r["job_id"],
            "job_type": r["job_type"],
            "case_id": r["case_id"],
            "status": r["status"],
            "summary": json.loads(r["summary_json"]) if r["summary_json"] else None,
            "error": r["error"],
            "created_at": r["created_at"],
            "finished_at": r["finished_at"],
        }

    def finish_job(
        self,
        job_id: str,
        *,
        status: str,
        summary: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = ?, summary_json = ?, error = ?, finished_at = ? WHERE job_id = ? AND status NOT IN ('cancelled','failed','succeeded')",
                (
                    status,
                    json.dumps(summary, ensure_ascii=False) if summary is not None else None,
                    error,
                    now,
                    job_id,
                ),
            )

    def list_jobs(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT job_id, job_type, case_id, status, summary_json, error, created_at, finished_at "
                "FROM jobs ORDER BY status IN ('running','paused','pausing','cancelling') DESC, created_at DESC, rowid DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [
            {
                "job_id": r["job_id"],
                "job_type": r["job_type"],
                "case_id": r["case_id"],
                "status": r["status"],
                "summary": json.loads(r["summary_json"]) if r["summary_json"] else None,
                "error": r["error"],
                "created_at": r["created_at"],
                "finished_at": r["finished_at"],
            }
            for r in rows
        ]
