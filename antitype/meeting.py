"""Live, speaker-named meeting transcript from the Fireflies Realtime API (beta)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import aiohttp
import socketio

logger = logging.getLogger(__name__)

_GRAPHQL_URL = "https://api.fireflies.ai/graphql"
_REALTIME_URL = "wss://api.fireflies.ai"
_ACTIVE_QUERY = "query { active_meetings { id title state } }"
_MAX_CHUNKS = 400


class FirefliesFeed:
    """Follows one of the user's active Fireflies meetings and keeps its recent transcript."""

    def __init__(self, api_key: str, *, title: str = "", poll_sec: float = 20.0) -> None:
        self._auth = f"Bearer {api_key}"
        self._title = title.strip().lower()
        self._poll_sec = poll_sec
        self._chunks: dict[str, dict[str, Any]] = {}
        self._meeting: dict[str, Any] | None = None
        self._last_note = ""

    def _note(self, text: str) -> None:
        """Log a status line only when it changes, so polling stays quiet."""
        if text != self._last_note:
            self._last_note = text
            level = logging.WARNING if "restart" in text else logging.INFO
            logger.log(level, "[Fireflies] %s", text)

    def add_chunk(self, event: Any) -> None:
        data = event.get("payload", event) if isinstance(event, dict) else None
        if not isinstance(data, dict) or not str(data.get("text") or "").strip():
            return
        chunk_id = str(data.get("chunk_id") or "")
        if not chunk_id:
            return
        # A revised segment arrives again under the same chunk_id and replaces the old text.
        self._chunks[chunk_id] = data
        while len(self._chunks) > _MAX_CHUNKS:
            del self._chunks[next(iter(self._chunks))]

    def context(self, *, max_chars: int = 6000) -> str:
        """Recent transcript as `Speaker: text` lines, newest kept when trimming."""
        if self._meeting is None or not self._chunks:
            return ""
        turns: list[list[str]] = []
        for c in sorted(self._chunks.values(), key=lambda c: float(c.get("start_time") or 0)):
            speaker = " ".join(str(c.get("speaker_name") or "Unknown speaker").split())
            text = " ".join(str(c["text"]).split())
            if turns and turns[-1][0] == speaker:
                turns[-1][1] += f" {text}"
            else:
                turns.append([speaker, text])
        body = "\n".join(f"{s}: {t}" for s, t in turns)
        if len(body) > max_chars:
            body = "…" + body[-max_chars:]
        return body

    async def _find_meeting(self, http: aiohttp.ClientSession) -> dict[str, Any] | None:
        async with http.post(
            _GRAPHQL_URL, json={"query": _ACTIVE_QUERY}, headers={"Authorization": self._auth}
        ) as resp:
            if resp.status in (401, 403):
                raise PermissionError("Fireflies rejected the API key")
            resp.raise_for_status()
            body = await resp.json()
        if body.get("errors"):
            raise RuntimeError(str(body["errors"][0].get("message", "GraphQL error")))
        found = [
            m
            for m in (body.get("data") or {}).get("active_meetings") or []
            if self._title in str(m.get("title") or "").lower()
        ]
        if len(found) > 1:
            self._note(
                f"{len(found)} meetings match; restart with part of the meeting title to pick one."
            )
            return None
        if not found:
            self._note("Waiting for an active meeting…")
            return None
        return found[0]

    async def _stream(self, http: aiohttp.ClientSession, meeting: dict[str, Any]) -> None:
        sio = socketio.AsyncClient(reconnection=False)
        ended = asyncio.Event()
        rejected = False

        async def _on_chunk(event: Any = None) -> None:
            self.add_chunk(event)

        async def _on_auth_failed(_event: Any = None) -> None:
            nonlocal rejected
            rejected = True
            ended.set()

        async def _on_end(*_args: Any) -> None:
            ended.set()

        sio.on("transcription.broadcast", _on_chunk)
        sio.on("auth.failed", _on_auth_failed)
        for name in ("connection.error", "server.error", "disconnect"):
            sio.on(name, _on_end)

        if self._meeting is None or self._meeting["id"] != meeting["id"]:
            self._chunks.clear()
        self._meeting = meeting
        try:
            await sio.connect(
                _REALTIME_URL,
                socketio_path="/ws/realtime",
                transports=["websocket"],
                auth={"token": self._auth, "transcriptId": meeting["id"]},
            )
            self._note(f"Following meeting: {meeting.get('title')}")
            while not ended.is_set():
                try:
                    await asyncio.wait_for(ended.wait(), timeout=60.0)
                except asyncio.TimeoutError:
                    current = await self._find_meeting(http)
                    if current is None or current["id"] != meeting["id"]:
                        self._meeting = None
                        break
        finally:
            await sio.disconnect()
        if rejected:
            raise PermissionError("Fireflies refused the live transcript for this API key")

    async def run(self) -> None:
        """Follow meetings until cancelled. Failures never affect the call itself."""
        timeout = aiohttp.ClientTimeout(total=15)
        async with aiohttp.ClientSession(timeout=timeout) as http:
            while True:
                try:
                    meeting = await self._find_meeting(http)
                    if meeting is None:
                        self._meeting = None
                    else:
                        await self._stream(http, meeting)
                except PermissionError as exc:
                    self._meeting = None
                    logger.error("[Fireflies] %s; continuing without the transcript.", exc)
                    return
                except Exception as exc:
                    self._note(f"Connection problem ({type(exc).__name__}); retrying.")
                await asyncio.sleep(self._poll_sec)
