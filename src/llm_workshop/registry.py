"""Cached view of the models on disk.

A scan re-reads every header, which is fast but not free, and the model list is
hit on every page load. The registry keeps the last scan and hands it out until
something asks for a refresh.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from . import paths
from .adapters import Adapter, scan_adapters
from .discovery import Model, scan


class ModelRegistry:
    def __init__(
        self, roots: list[Path] | None = None, adapter_roots: list[Path] | None = None
    ) -> None:
        self._roots = roots
        self._adapter_roots = adapter_roots
        self._lock = threading.Lock()
        self._models: list[Model] = []
        self._by_id: dict[str, Model] = {}
        self._adapters: list[Adapter] = []
        self._adapters_by_id: dict[str, Adapter] = {}
        self._scanned_at: float | None = None

    @property
    def roots(self) -> list[Path]:
        return self._roots if self._roots is not None else paths.model_roots()

    @property
    def adapter_roots(self) -> list[Path]:
        return self._adapter_roots if self._adapter_roots is not None else paths.adapter_roots()

    @property
    def scanned_at(self) -> float | None:
        return self._scanned_at

    def refresh(self) -> list[Model]:
        # Scan outside the lock: it does real I/O, and holding the lock across it
        # would serialise every concurrent request behind a full rescan. Adapters
        # are scanned in the same pass, so one refresh keeps both views current.
        models = scan(self.roots)
        adapters = scan_adapters(self.adapter_roots)
        with self._lock:
            self._models = models
            self._by_id = {m.id: m for m in models}
            self._adapters = adapters
            self._adapters_by_id = {a.id: a for a in adapters}
            self._scanned_at = time.time()
        return models

    def all(self) -> list[Model]:
        with self._lock:
            if self._scanned_at is not None:
                return self._models
        return self.refresh()

    def get(self, model_id: str) -> Model | None:
        self.all()  # ensure the first scan has happened
        with self._lock:
            return self._by_id.get(model_id)

    def all_adapters(self) -> list[Adapter]:
        self.all()  # ensure the first scan has happened
        with self._lock:
            return self._adapters

    def get_adapter(self, adapter_id: str) -> Adapter | None:
        self.all()  # ensure the first scan has happened
        with self._lock:
            return self._adapters_by_id.get(adapter_id)


#: Process-wide registry used by the web app.
registry = ModelRegistry()
