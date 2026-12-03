"""Atomic, local job persistence. Credentials never enter this store."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ACTIVE_STATUSES = {"queued", "downloading", "analyzing", "rendering"}
IDENTIFIER = re.compile(r"^[a-f0-9]{32}$")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class JobStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.jobs_root = self.root / "jobs"
        self.uploads_root = self.root / "uploads"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.uploads_root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self.warnings: list[str] = []
        self.load()

    def job_dir(self, job_id: str) -> Path:
        if not IDENTIFIER.fullmatch(job_id):
            raise KeyError("作業が見つかりません。")
        return self.jobs_root / job_id

    def load(self) -> None:
        for path in self.jobs_root.glob("*/job.json"):
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
                job_id = value["id"]
                if not IDENTIFIER.fullmatch(job_id) or path.parent.name != job_id:
                    raise ValueError("invalid identity")
                if value.get("status") in ACTIVE_STATUSES:
                    value["status"] = "interrupted"
                    value["stage"] = "前回の処理が中断されました。「再開」で保存済みの工程から続けられます。"
                    value["updated_at"] = now()
                    atomic_json(path, value)
                self.jobs[job_id] = value
            except (ValueError, KeyError, OSError, TypeError):
                self.warnings.append(f"読み込めない作業記録があります: {path.parent.name}")

    def save(self, job: dict) -> None:
        job["updated_at"] = now()
        self.jobs[job["id"]] = job
        atomic_json(self.job_dir(job["id"]) / "job.json", job)

    def get(self, job_id: str) -> dict:
        self.job_dir(job_id)
        if job_id not in self.jobs:
            raise KeyError("作業が見つかりません。")
        return self.jobs[job_id]

    def all(self) -> list[dict]:
        return sorted(self.jobs.values(), key=lambda job: job.get("updated_at", ""), reverse=True)
