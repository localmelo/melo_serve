"""The front's model status carries the context window the backend reports.

oMLX tells each model's ``max_context_window`` in its own ``/v1/models/status``,
Splash its ``context_length`` in ``/v1/models``; the front asks for it when a client
asks for the status, and adds nothing else.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from melo_serve.client import Client
from tests.conftest import records, running

ROUTE = "/v1/models/status"
OMLX = {"picks": {"chat": "chat-o", "embedding": "embed-a"}}
TODAY = {"id", "model_alias", "model_type", "loaded", "engine", "source"}


def backend_says(tmp_path: Path, **spec: Any) -> None:
    (tmp_path / "status.json").write_text(json.dumps(spec), encoding="utf-8")


def asked(tmp_path: Path, served: str | None = None) -> list[dict[str, Any]]:
    return [
        r
        for r in records(tmp_path / "record.jsonl")
        if r["path"] == ROUTE and served in (None, r["served"])
    ]


async def entries(front: httpx.AsyncClient) -> dict[str, dict[str, Any]]:
    reply = await front.get(ROUTE)
    assert reply.status_code == 200
    return {m["id"]: m for m in reply.json()["models"]}


async def start_chat(front: httpx.AsyncClient, model: str = "chat-o") -> None:
    reply = await front.post("/v1/chat/completions", json={"model": model})
    assert reply.status_code == 200


async def test_the_chat_entry_carries_the_number_the_backend_gives(
    tmp_path: Path,
) -> None:
    async with running(tmp_path, **OMLX) as (engine, front):
        await start_chat(front)
        await front.post("/v1/embeddings", json={"model": "embed-a", "input": "x"})
        found = await entries(front)
        assert set(found) == {"chat-o", "embed-a"}
        assert found["chat-o"]["max_context_window"] == 8192
        assert set(found["chat-o"]) == TODAY | {"max_context_window"}
        assert found["chat-o"]["id"] == "chat-o"
        assert found["chat-o"]["model_alias"] == "o"
        # Rule 6: the embedding role's entry carries none, and none was asked for.
        assert set(found["embed-a"]) == TODAY
        assert len(asked(tmp_path, "chat-o")) == 1
        assert asked(tmp_path, "embed-a") == []


async def test_nothing_else_of_the_backends_reply_passes(tmp_path: Path) -> None:
    async with running(tmp_path, **OMLX) as (engine, front):
        await start_chat(front)
        reply = await front.get(ROUTE)
        text = reply.text
        assert "other-model" not in text and "999" not in text
        assert "/secret" not in text and "model_path" not in text
        assert [m["id"] for m in reply.json()["models"]] == ["chat-o", "embed-a"]
        listed = (await front.get("/v1/models")).json()["data"]
        assert all("max_context_window" not in m for m in listed)


async def test_the_request_carries_the_backends_key_to_the_slots_address(
    tmp_path: Path,
) -> None:
    async with running(tmp_path, **OMLX) as (engine, front):
        await start_chat(front)
        await front.get(ROUTE)
        slot = engine.slots["chat"]
        assert slot.instance is not None
        (seen,) = asked(tmp_path, "chat-o")
        assert seen["auth"] == f"Bearer {slot.instance.key}"
        assert slot.instance.base.startswith("http://127.0.0.1:")


BAD = {
    "no entry for the model": {
        "body": {"models": [{"id": "x", "max_context_window": 5}]}
    },
    "null": {"body": {"models": [{"id": "chat-o", "max_context_window": None}]}},
    "zero": {"body": {"models": [{"id": "chat-o", "max_context_window": 0}]}},
    "negative": {"body": {"models": [{"id": "chat-o", "max_context_window": -4096}]}},
    "a bool": {"body": {"models": [{"id": "chat-o", "max_context_window": True}]}},
    "a string": {"body": {"models": [{"id": "chat-o", "max_context_window": "8192"}]}},
    "a float": {"body": {"models": [{"id": "chat-o", "max_context_window": 8192.5}]}},
    "a list": {"body": {"models": [{"id": "chat-o", "max_context_window": [8192]}]}},
    "no field": {"body": {"models": [{"id": "chat-o"}]}},
    "models is not a list": {"body": {"models": {"chat-o": 8192}}},
    "a list at the top": {"body": [{"id": "chat-o", "max_context_window": 8192}]},
    "an entry that is not an object": {"body": {"models": ["chat-o", 8192]}},
    "not JSON": {"raw": "<html>oops</html>"},
    "empty": {"raw": ""},
    "an error status with a good body": {
        "status": 500,
        "body": {"models": [{"id": "chat-o", "max_context_window": 8192}]},
    },
    "not found": {"status": 404, "body": {"error": "no"}},
    "no content": {"status": 204, "raw": ""},
    "a dropped connection": {"drop": True},
}


@pytest.mark.parametrize("spec", BAD.values(), ids=BAD.keys())
async def test_a_reply_that_is_not_a_positive_int_leaves_the_entry_as_today(
    tmp_path: Path, spec: dict[str, Any]
) -> None:
    async with running(tmp_path, **OMLX) as (engine, front):
        await start_chat(front)
        backend_says(tmp_path, **spec)
        found = await entries(front)
        assert set(found["chat-o"]) == TODAY
        # One ask. (aiohttp itself sends a GET once more when a backend drops the
        # connection with no reply at all; the front adds no retry of its own.)
        assert len(asked(tmp_path, "chat-o")) == (2 if spec.get("drop") else 1)


async def test_a_backend_that_is_not_running_is_not_asked(tmp_path: Path) -> None:
    async with running(tmp_path, **OMLX) as (engine, front):
        found = await entries(front)  # nothing has started yet
        assert set(found["chat-o"]) == TODAY and not found["chat-o"]["loaded"]
        assert asked(tmp_path) == []

        await start_chat(front)
        assert (await entries(front))["chat-o"]["max_context_window"] == 8192
        slot = engine.slots["chat"]
        assert slot.instance is not None
        os.kill(slot.instance.child.pid, signal.SIGKILL)
        for _ in range(100):
            if not slot.instance.child.alive:
                break
            await asyncio.sleep(0.05)
        before = len(asked(tmp_path))
        assert set((await entries(front))["chat-o"]) == TODAY
        assert len(asked(tmp_path)) == before


@pytest.mark.parametrize("mode", ["hang", "endless"])
async def test_a_slow_or_endless_backend_does_not_slow_the_status_reply_past_one_second(
    tmp_path: Path, mode: str
) -> None:
    """The app reads this route with a 1.0 s limit to learn which models are in
    memory: a backend that hangs or never stops writing must not push the front's
    reply past it. The reply is still 200 and has no length."""
    async with running(tmp_path, **OMLX) as (engine, front):
        await start_chat(front)
        backend_says(tmp_path, **{mode: True})
        began = time.monotonic()
        found = await entries(front)
        took = time.monotonic() - began
        assert took < 1.0, took
        assert set(found["chat-o"]) == TODAY
        assert len(asked(tmp_path, "chat-o")) == 1
        # The front still serves.
        assert (await front.get("/health")).json()["state"] == "ready"


async def test_the_number_follows_the_backends_answer_and_does_not_outlive_a_switch(
    tmp_path: Path,
) -> None:
    def says(**limits: Any) -> None:
        models = [{"id": k, "max_context_window": v} for k, v in limits.items()]
        backend_says(tmp_path, body={"models": models})

    async with running(tmp_path, **OMLX) as (engine, front):
        await start_chat(front)
        says(**{"chat-o": 32768})
        assert (await entries(front))["chat-o"]["max_context_window"] == 32768
        says(**{"chat-o": 4096})  # the backend lowers it once the model is loaded
        assert (await entries(front))["chat-o"]["max_context_window"] == 4096
        says(**{"chat-o": None})
        assert set((await entries(front))["chat-o"]) == TODAY

        says(**{"chat-o": 4096, "chat-p": 2048})
        await asyncio.to_thread(Client().switch, "p")
        after = await entries(front)
        assert "chat-o" not in after
        assert after["chat-p"]["max_context_window"] == 2048  # chat-p's, not chat-o's
        says(**{"chat-o": 4096})  # the backend names only the old model
        assert set((await entries(front))["chat-p"]) == TODAY
        says(**{"chat-p": 1024})
        assert (await entries(front))["chat-p"]["max_context_window"] == 1024


async def test_splash_tells_its_length_in_its_model_list(tmp_path: Path) -> None:
    async with running(tmp_path) as (engine, front):  # chat-a is on Splash
        assert set((await entries(front))["chat-a"]) == TODAY  # not started yet
        await start_chat(front, "chat-a")
        found = await entries(front)
        assert found["chat-a"]["max_context_window"] == 8192
        assert set(found["chat-a"]) == TODAY | {"max_context_window"}
        slot = engine.slots["chat"]
        assert slot.instance is not None
        (seen,) = [
            r for r in records(tmp_path / "record.jsonl") if r["path"] == "/v1/models"
        ]
        assert seen["auth"] == f"Bearer {slot.instance.key}"


@pytest.mark.parametrize("length", [None, 0, -4096, True, "8192", 8192.5, [8192]])
async def test_a_splash_length_that_is_not_a_positive_int_is_left_out(
    tmp_path: Path, length: object
) -> None:
    async with running(tmp_path) as (engine, front):
        await start_chat(front, "chat-a")
        backend_says(
            tmp_path, body={"data": [{"id": "chat-a", "context_length": length}]}
        )
        assert set((await entries(front))["chat-a"]) == TODAY


async def test_a_backend_with_no_such_route_is_not_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with running(tmp_path, **OMLX) as (engine, front):
        monkeypatch.setattr(engine.adapters["omlx"], "context_path", lambda: "")
        await start_chat(front)
        assert set((await entries(front))["chat-o"]) == TODAY
        assert asked(tmp_path) == []
