"""Shared event-loop-keyed ``httpx.AsyncClient`` pool for tool modules.

Each tool module keeps keep-alive connections warm across requests while staying
safe across multiple event loops (e.g. ``asyncio.run`` in tests) and monkeypatched
``httpx.AsyncClient`` subclasses (``patch_httpx``).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

import httpx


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
