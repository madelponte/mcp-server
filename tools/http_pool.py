"""Shared event-loop-keyed ``httpx.AsyncClient`` pool for tool modules.

Each tool module keeps keep-alive connections warm across requests while staying
safe across multiple event loops (e.g. ``asyncio.run`` in tests) and monkeypatched
``httpx.AsyncClient`` subclasses (``patch_httpx``).
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import time
from collections.abc import Callable
from typing import Any, Literal

import anyio
import httpx


class RequestQueue:
    """Serialize async requests with a quiet period between consecutive calls.

    ``space_from="end"`` (default) enforces a quiet period after each call
    completes; ``space_from="start"`` spaces consecutive request starts while
    still holding the lock across the call so slow requests cannot overlap.
    A non-positive delay disables serialization and throttling.
    """

    def __init__(self, *, space_from: Literal["end", "start"] = "end") -> None:
        self._lock = anyio.Lock()
        self._space_from = space_from
        self._last_at: float | None = None

    async def _wait(self, delay_seconds: float) -> None:
        if self._last_at is not None:
            wait = self._last_at + delay_seconds - time.monotonic()
            if wait > 0:
                await anyio.sleep(wait)

    @asynccontextmanager
    async def request_slot(self, delay_seconds: float):
        if delay_seconds <= 0:
            yield
            return
        async with self._lock:
            await self._wait(delay_seconds)
            if self._space_from == "start":
                self._last_at = time.monotonic()
                yield
            else:
                try:
                    yield
                finally:
                    self._last_at = time.monotonic()


class AsyncClientPool:
    """Pool ``httpx.AsyncClient`` instances keyed by loop, client class, and key."""

    def __init__(self, label: str, *, log: logging.Logger | None = None) -> None:
        self.label = label
        self._log = log or logging.getLogger(__name__)
        self._clients: dict[Any, httpx.AsyncClient] = {}

    @property
    def clients(self) -> dict[Any, httpx.AsyncClient]:
        return self._clients

    def get(
        self,
        key: Any = (),
        factory: Callable[[], httpx.AsyncClient] | None = None,
    ) -> httpx.AsyncClient:
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = 0
        full_key = (loop_id, id(httpx.AsyncClient), key)
        client = self._clients.get(full_key)
        if client is None or client.is_closed:
            client = factory() if factory is not None else httpx.AsyncClient()
            self._clients[full_key] = client
        return client

    async def aclose(self) -> None:
        for client in list(self._clients.values()):
            try:
                await client.aclose()
            except Exception:
                self._log.exception("Failed to close a shared %s client.", self.label)
        self._clients.clear()

    def clear(self) -> None:
        self._clients.clear()
