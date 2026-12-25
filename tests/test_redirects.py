"""HTTP 3xx redirects are never followed by the engine or the router.

Backends sit on 127.0.0.1 and carry a per-process Bearer token; following a
3xx ``Location`` would send requests (and potentially credentials) elsewhere.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from aiohttp import web

from melo_serve import procs, router, settings
from melo_serve.adapters import OmlxAdapter
from melo_serve.catalog import Catalog, Pick, pick_from_dict
from melo_serve.engine import Engine, EngineError, Instance

SECRET = "secret-backend-token"


@dataclass
class _FakeProcess:
    returncode: int | None = None


@dataclass
class _AliveChild:
    pid: int = 12345
    started_at: float = 0.0
    process: _FakeProcess = field(default_factory=_FakeProcess)

    @property
    def alive(self) -> bool:
        return self.process.returncode is None


@dataclass
class _RedirectRig:
    redirector_port: int
    canary_url: str
    same_origin_canary_url: str
    redirect_hits: list[dict[str, Any]]
    canary_hits: list[dict[str, Any]]
    set_location: list[str]


def _canary_payload() -> dict[str, Any]:
    return {
        "status": "ok",
        "models": [{"id": "chat-o", "max_context_window": 4096}],
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}}],
        "data": [{"index": 0, "embedding": [0.5] * 8}],
        "released": True,
    }


@contextlib.asynccontextmanager
async def _redirect_rig() -> AsyncIterator[_RedirectRig]:
    """Start a 302 redirector server and a separate canary HTTP server."""
    redirect_hits: list[dict[str, Any]] = []
    canary_hits: list[dict[str, Any]] = []
    target_location: list[str] = [""]

    async def on_canary(request: web.Request) -> web.Response:
        canary_hits.append(
            {
                "method": request.method,
                "path": request.raw_path,
                "headers": dict(request.headers),
            }
        )
        return web.json_response(_canary_payload())

    async def on_redirect(request: web.Request) -> web.Response:
        if request.path == "/same-origin-canary":
            return await on_canary(request)
        redirect_hits.append(
            {
                "method": request.method,
                "path": request.raw_path,
                "headers": dict(request.headers),
            }
        )
        return web.Response(status=302, headers={"Location": target_location[0]})

    canary_app = web.Application()
    canary_app.router.add_route("*", "/{tail:.*}", on_canary)
    canary_runner = web.AppRunner(canary_app)
    await canary_runner.setup()

    redir_app = web.Application()
    redir_app.router.add_route("*", "/{tail:.*}", on_redirect)
    redir_runner = web.AppRunner(redir_app)
    await redir_runner.setup()

    try:
        canary_site = web.TCPSite(canary_runner, "127.0.0.1", 0)
        await canary_site.start()
        canary_port = int(canary_runner.addresses[0][1])

        redir_site = web.TCPSite(redir_runner, "127.0.0.1", 0)
        await redir_site.start()
        redir_port = int(redir_runner.addresses[0][1])

        canary_url = f"http://127.0.0.1:{canary_port}/canary"
        same_origin_url = f"http://127.0.0.1:{redir_port}/same-origin-canary"
        target_location[0] = canary_url
        yield _RedirectRig(
            redirector_port=redir_port,
            canary_url=canary_url,
            same_origin_canary_url=same_origin_url,
            redirect_hits=redirect_hits,
            canary_hits=canary_hits,
            set_location=target_location,
        )
    finally:
        await redir_runner.cleanup()
        await canary_runner.cleanup()


def _omlx_pick(tmp_path: Path) -> Pick:
    model_dir = tmp_path / "chat-o"
    model_dir.mkdir(exist_ok=True)
    return pick_from_dict(
        {
            "id": "chat-o",
            "role": "chat",
            "backend": "omlx",
            "source": str(model_dir),
        }
    )


def _make_engine(
    tmp_path: Path,
    pick: Pick,
    port: int,
    *,
    idle_release: str = "off",
    start_timeout: str = "0.3s",
) -> tuple[Engine, Instance]:
    cfg = settings.from_dict(
        {
            "port": 0,
            "idle_release": idle_release,
            "start_timeout": start_timeout,
            "picks": {"chat": pick.id},
        }
    )
    engine = Engine(cfg, Catalog([pick]), {"omlx": OmlxAdapter()})
    inst = Instance(
        pick=pick,
        port=port,
        key=SECRET,
        child=cast(procs.Child, _AliveChild()),
    )
    slot = engine.slots["chat"]
    slot.pick = pick
    slot.instance = inst
    slot.status = "ready"
    slot.loaded = True
    return engine, inst


def _assert_no_canary_leak(rig: _RedirectRig) -> None:
    assert rig.canary_hits == []
    assert not any("Authorization" in hit["headers"] for hit in rig.canary_hits)


async def test_context_length_refuses_302_redirect(tmp_path: Path) -> None:
    pick = _omlx_pick(tmp_path)
    async with _redirect_rig() as rig:
        engine, _ = _make_engine(tmp_path, pick, rig.redirector_port)
        try:
            result = await engine.context_length("chat")
            assert result is None
            assert len(rig.redirect_hits) == 1
            assert rig.redirect_hits[0]["path"] == "/v1/models/status"
            _assert_no_canary_leak(rig)
        finally:
            await engine.aclose()


@pytest.mark.parametrize("target", ["external", "same-origin"])
async def test_wait_ready_refuses_302_redirect_and_leaks_no_auth(
    tmp_path: Path, target: str
) -> None:
    pick = _omlx_pick(tmp_path)
    async with _redirect_rig() as rig:
        if target == "same-origin":
            rig.set_location[0] = rig.same_origin_canary_url
        engine, inst = _make_engine(
            tmp_path, pick, rig.redirector_port, start_timeout="0.3s"
        )
        adapter = engine.adapters["omlx"]
        try:
            with pytest.raises(EngineError) as exc_info:
                await engine._wait_ready(adapter, inst)
            assert exc_info.value.kind == "start_failed"
            assert len(rig.redirect_hits) >= 1
            assert (
                rig.redirect_hits[0]["headers"].get("Authorization")
                == f"Bearer {SECRET}"
            )
            _assert_no_canary_leak(rig)
        finally:
            await engine.aclose()


async def test_probe_refuses_302_redirect(tmp_path: Path) -> None:
    pick = _omlx_pick(tmp_path)
    async with _redirect_rig() as rig:
        engine, inst = _make_engine(tmp_path, pick, rig.redirector_port)
        adapter = engine.adapters["omlx"]
        try:
            with pytest.raises(EngineError) as exc_info:
                await engine._probe(adapter, inst, "chat")
            assert exc_info.value.kind == "start_failed"
            assert "HTTP 302" in str(exc_info.value)
            assert len(rig.redirect_hits) == 1
            assert rig.redirect_hits[0]["path"] == "/v1/chat/completions"
            _assert_no_canary_leak(rig)
        finally:
            await engine.aclose()


async def test_idle_loop_refuses_302_redirect(tmp_path: Path) -> None:
    pick = _omlx_pick(tmp_path)
    async with _redirect_rig() as rig:
        engine, _ = _make_engine(
            tmp_path, pick, rig.redirector_port, idle_release="0.05s"
        )
        engine.slots["chat"].last_used = 0.0
        task = asyncio.create_task(engine.idle_loop())
        try:
            for _ in range(50):
                if rig.redirect_hits:
                    break
                await asyncio.sleep(0.05)
            engine.closing = True
            await asyncio.wait_for(task, timeout=2.0)
            assert len(rig.redirect_hits) >= 1
            assert rig.redirect_hits[0]["path"] == "/v1/models/chat-o/unload"
            _assert_no_canary_leak(rig)
        finally:
            engine.closing = True
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await engine.aclose()


async def test_router_relay_refuses_302_redirect_regression_pin(
    tmp_path: Path,
) -> None:
    pick = _omlx_pick(tmp_path)
    async with _redirect_rig() as rig:
        engine, _ = _make_engine(tmp_path, pick, rig.redirector_port)
        front_runner: web.AppRunner | None = None
        try:
            front_port = procs.free_port()
            engine.port = front_port
            front_runner = web.AppRunner(router.build(engine))
            await front_runner.setup()
            front_site = web.TCPSite(front_runner, "127.0.0.1", front_port)
            await front_site.start()

            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{front_port}",
                timeout=10,
                trust_env=False,
            ) as client:
                reply = await client.post(
                    "/v1/chat/completions", json={"model": "chat-o"}
                )
            assert reply.status_code == 302
            assert reply.headers["location"] == rig.canary_url
            assert len(rig.redirect_hits) == 1
            assert (
                rig.redirect_hits[0]["headers"].get("Authorization")
                == f"Bearer {SECRET}"
            )
            _assert_no_canary_leak(rig)
        finally:
            if front_runner is not None:
                await front_runner.cleanup()
            await engine.aclose()
