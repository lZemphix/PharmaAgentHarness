"""Deterministic file-based cache / replay store for DailyMed and PubMed API responses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal


class MedicalAPICache:
    """File-backed cache supporting 'live', 'replay', and 'record' modes."""

    def __init__(
        self,
        cache_dir: Path | str = ".cache/medical_api",
        mode: Literal["live", "replay", "record"] = "live",
        persistent_enabled: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.mode = mode
        self.persistent_enabled = persistent_enabled

    @property
    def can_read(self) -> bool:
        return self.mode == "replay" or (self.mode == "live" and self.persistent_enabled)

    @property
    def can_write(self) -> bool:
        return self.mode == "record" or (self.mode == "live" and self.persistent_enabled)

    def _entry_path(self, source: str, key: str) -> Path:
        digest = hashlib.sha256(f"{source}:{key}".encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / source.lower() / f"{digest}.json"

    def get(self, source: str, key: str) -> dict[str, Any] | None:
        if not self.can_read:
            return None
        path = self._entry_path(source, key)
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "payload" in data:
                return data
        except Exception:
            return None
        return None

    def put(self, source: str, key: str, payload: Any, content_type: str = "json") -> None:
        if not self.can_write:
            return
        path = self._entry_path(source, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "source": source,
            "key": key,
            "content_type": content_type,
            "payload": payload,
        }
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
