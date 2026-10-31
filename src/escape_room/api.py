"""HTTP API for the web front-end: provider list and live episodes streamed as Server-Sent Events.

Stored experiment results are read by the front-end straight from ``experiments/results``; this API only
does what needs Python: running an episode. One episode runs at a time (a single 8 GB GPU), and a client that
disconnects cancels its episode at the next event.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import threading
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from escape_room.config import OllamaProvider, OpenAIProvider, TransformersProvider, load_config
from escape_room.llm import LLMClient, create_client
from escape_room.runner import EpisodeSpec, run_episode

app = FastAPI(title="Escape room API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "ESCAPE_ROOM_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(","),
    allow_methods=["GET"],
    allow_headers=["*"],
)

_config = load_config()
_clients: dict[str, LLMClient] = {}
_episode_lock = threading.Lock()
_workers: set[asyncio.Task[None]] = set()  # strong references keep running episodes alive


class EpisodeCancelledError(RuntimeError):
    pass


@app.get("/api/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.get("/api/providers")
def providers() -> list[dict[str, Any]]:
    out = []
    for name, cfg in _config.providers.items():
        match cfg:
            case OllamaProvider():
                ready, note = _ollama_has(cfg), "local GPU (Ollama)"
            case TransformersProvider():
                ready, note = importlib.util.find_spec("torch") is not None, "local GPU (transformers)"
            case OpenAIProvider():
                ready, note = bool(os.environ.get(cfg.api_key_env)), f"API ({cfg.base_url})"
        out.append(
            {
                "name": name,
                "model": cfg.model,
                "kind": cfg.kind,
                "ready": ready,
                "note": note,
                "default": name == _config.experiment.default_provider,
            }
        )
    return out


def _ollama_has(cfg: OllamaProvider) -> bool:
    try:
        tags = httpx.get(f"{os.environ.get('OLLAMA_BASE_URL', cfg.base_url)}/api/tags", timeout=3).json()
    except (httpx.HTTPError, ValueError):
        return False
    return any(m.get("name") == cfg.model for m in tags.get("models", []))


@app.get("/api/episodes/live")
async def live_episode(
    system: Literal["two_agent", "baseline"] = "two_agent", provider: str | None = None, seed: int = 11
) -> EventSourceResponse:
    try:
        name, provider_cfg = _config.provider(provider)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    if not _episode_lock.acquire(blocking=False):
        raise HTTPException(409, "another episode is running; try again when it ends")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    cancelled = threading.Event()

    def publish(event: dict[str, Any]) -> None:
        if cancelled.is_set():
            raise EpisodeCancelledError
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def work() -> None:
        try:
            if name not in _clients:
                publish({"kind": "status", "message": f"loading {provider_cfg.model} ..."})
                _clients[name] = create_client(provider_cfg, _config.generation)
            spec = EpisodeSpec(f"live-{system}-s{seed}", system, seed, provider=name)
            run_episode(spec, _clients[name], _config, listener=publish)
        except EpisodeCancelledError:
            pass
        except Exception as exc:  # reported to the browser instead of a silent broken stream
            loop.call_soon_threadsafe(
                queue.put_nowait, {"kind": "error", "message": f"{type(exc).__name__}: {exc}"}
            )
        finally:
            _episode_lock.release()
            loop.call_soon_threadsafe(queue.put_nowait, None)

    # Started here (not inside the stream) so the lock is always released, even if nobody reads the stream.
    worker = asyncio.create_task(asyncio.to_thread(work))
    _workers.add(worker)
    worker.add_done_callback(_workers.discard)

    async def stream() -> AsyncIterator[dict[str, str]]:
        try:
            while (event := await queue.get()) is not None:
                # unnamed SSE messages: the browser's EventSource.onmessage receives every kind
                yield {"data": json.dumps(event, ensure_ascii=False)}
        finally:
            cancelled.set()  # the worker stops at its next event

    return EventSourceResponse(stream())
