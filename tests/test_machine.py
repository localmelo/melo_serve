"""The picks data for an overview: reason codes, the machine block, disk sizes.

Temp folders only: no real Splash folder, no real Hugging Face cache.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from melo_serve import fit, settings
from melo_serve.adapters import default_adapters
from melo_serve.catalog import Catalog, Pick, pick_from_dict
from melo_serve.engine import pick_rows

GIB = fit.GIB
MEMORY = fit.Memory(64 * GIB, 80.0)


def pick(**entry: Any) -> Pick:
    base = {"role": "chat", "mem_gb": 16, "measured_ram_gb": 64}
    return pick_from_dict({**base, **entry})


def rows(
    tmp_path: Path,
    picks: list[Pick],
    memory: fit.Memory | None = MEMORY,
    current: dict[str, tuple[Pick, bool]] | None = None,
) -> dict[str, Any]:
    config = settings.from_dict(
        {
            "hf_home": str(tmp_path / "hf"),
            "backends": {"splash": {"models_dir": str(tmp_path / "splash")}},
        }
    )
    return pick_rows(Catalog(picks), default_adapters(), config, memory, current or {})


def by_id(view: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["id"]: row for row in view["picks"]}


def omlx_folder(path: Path, weights: int = 1000) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"x" * weights)
    return path


def test_every_reason_for_a_pick_that_cannot_load_has_a_code(tmp_path: Path) -> None:
    cut = omlx_folder(tmp_path / "cut")
    (cut / "model.safetensors").unlink()
    index = {"weight_map": {"a": "m-1.safetensors", "b": "m-2.safetensors"}}
    (cut / "model.safetensors.index.json").write_text(json.dumps(index))
    (cut / "m-1.safetensors").write_bytes(b"x")  # the second shard is missing
    bad_index = omlx_folder(tmp_path / "bad")
    (bad_index / "model.safetensors.index.json").write_text("{")
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "config.json").write_text("{}")  # no weights
    no_config = tmp_path / "noconf"
    no_config.mkdir()
    cases = {
        "a": ("splash", "org/m:Q4", "not_downloaded", {}),
        "b": ("omlx", "org/emb", "not_downloaded", {}),
        "c": ("omlx", str(tmp_path / "nowhere"), "folder_missing", {}),
        "d": ("omlx", str(no_config), "no_config", {}),
        "e": ("omlx", str(cut), "partial", {"missing": 1, "total": 2}),
        "f": ("omlx", str(bare), "no_weights", {}),
        "g": ("omlx", str(bad_index), "index_unreadable", {}),
        "h": ("splash", "nonsense", "bad_source", {}),
        "i": ("nope", "org/x", "backend_missing", {}),
    }
    picks = [
        pick(id=pick_id, backend=backend, source=source)
        for pick_id, (backend, source, *_) in cases.items()
    ]
    found = by_id(rows(tmp_path, picks))
    for pick_id, (_, _, code, args) in cases.items():
        row = found[pick_id]
        assert row["problem"], pick_id  # the English text stays
        assert (row["problem_code"], row["problem_args"]) == (code, args), pick_id


def test_a_pick_that_can_load_has_a_code_only_when_the_fit_has_something_to_say(
    tmp_path: Path,
) -> None:
    ready = [pick(id="m", backend="omlx", source=str(omlx_folder(tmp_path / "m")))]
    for free_pct, verdict, code, args in (
        (80.0, "fits", None, {}),
        (40.0, "alone", "tight", {"need_gb": 16.0, "after_pct": 15.0}),
        (
            20.0,
            "too_big",
            "too_big",
            {"need_gb": 16.0, "free_gb": 12.8, "after_pct": 0.0},  # -5 is cut at 0
        ),
        (
            2.0,
            "too_big",
            "too_big",
            {"need_gb": 16.0, "free_gb": 1.3, "after_pct": 0.0},  # an overrun
        ),
    ):
        row = by_id(rows(tmp_path, ready, fit.Memory(64 * GIB, free_pct)))["m"]
        assert row["problem"] == "" and row["fit"]["verdict"] == verdict
        assert (row["problem_code"], row["problem_args"]) == (code, args)
    # free_gb counts what the switch stops: 12.8 GB free (20% of 64 GB) + the 21 GB
    # served = 33.8 GB; a 48 GB pick is too big, a 30 GB one is not.
    served = pick(id="served", backend="omlx", mem_gb=21, source=ready[0].source)
    big = pick(id="big", backend="omlx", mem_gb=48, source=ready[0].source)
    mid = pick(id="mid", backend="omlx", mem_gb=30, source=ready[0].source)
    found = by_id(
        rows(
            tmp_path,
            [big, mid],
            fit.Memory(64 * GIB, 20.0),
            {"chat": (served, True)},
        )
    )
    assert found["big"]["problem_code"] == "too_big"
    assert found["big"]["problem_args"] == {
        "need_gb": 48.0,
        "free_gb": 33.8,  # 12.8 free + 21 stopped
        "after_pct": 0.0,
    }
    assert found["mid"]["problem_code"] != "too_big"
    # An estimated served figure cannot push it past the Mac's own memory.
    huge = pick(id="huge", backend="omlx", mem_gb=90, source=ready[0].source)
    over = pick(id="over", backend="omlx", mem_gb=60, source=ready[0].source)
    found = by_id(
        rows(
            tmp_path,
            [huge],
            fit.Memory(64 * GIB, 20.0),
            {"chat": (over, True)},
        )
    )
    assert found["huge"]["problem_args"]["free_gb"] == 64.0  # 12.8 + 60, cut at 64
    row = by_id(rows(tmp_path, ready, None))["m"]
    assert (row["problem_code"], row["problem_args"]) == ("memory_unknown", {})
    sizeless = pick(id="s", backend="omlx", source=ready[0].source, mem_gb=None)
    row = by_id(rows(tmp_path, [sizeless]))["s"]
    assert row["problem_code"] == "size_unknown"
    # A pick that is not downloaded says that, not what the fit would be.
    gone = pick(id="g", backend="omlx", source="org/gone")
    assert (
        by_id(rows(tmp_path, [gone], fit.Memory(64 * GIB, 20.0)))["g"]["problem_code"]
        == "not_downloaded"
    )


def test_disk_bytes_is_the_real_size_when_downloaded_else_the_catalogue(
    tmp_path: Path,
) -> None:
    own = omlx_folder(tmp_path / "own", weights=1000)  # config.json holds 2 bytes
    other = pick(id="gone", backend="omlx", source="org/gone", disk_gb=4)
    ready = pick(id="own", backend="omlx", source=str(own), disk_gb=4)
    nothing = pick(id="nodisk", backend="omlx", source="org/none")
    found = by_id(rows(tmp_path, [ready, other, nothing]))
    assert (found["own"]["disk_bytes"], found["own"]["disk_exact"]) == (1002, True)
    assert (found["gone"]["disk_bytes"], found["gone"]["disk_exact"]) == (
        4_000_000_000,  # disk_gb is decimal GB: 4 GB, not 4 GiB
        False,
    )
    assert found["own"]["disk_gb"] == 4  # the catalog number itself is as it was
    assert (found["nodisk"]["disk_bytes"], found["nodisk"]["disk_exact"]) == (
        None,
        False,
    )


def test_a_splash_pick_is_sized_through_its_links_and_a_shared_file_counts_once(
    tmp_path: Path,
) -> None:
    blob = tmp_path / "hf" / "hub" / "blobs" / "abc"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"x" * 5000)
    prepared = tmp_path / "splash" / "org" / "m:Q4"
    prepared.mkdir(parents=True)
    (prepared / "a.gguf").symlink_to(blob)
    (prepared / "b.gguf").symlink_to(blob)  # the same file twice
    (prepared / "c.gguf").write_bytes(b"x" * 100)
    same = tmp_path / "splash" / "org" / "n:Q4"  # a second pick sharing the blob
    same.mkdir(parents=True)
    (same / "a.gguf").symlink_to(blob)
    picks = [
        pick(id="m", backend="splash", source="org/m:Q4"),
        pick(id="n", backend="splash", source="org/n:Q4"),
    ]
    view = rows(tmp_path, picks)
    found = by_id(view)
    assert (found["m"]["disk_bytes"], found["n"]["disk_bytes"]) == (5100, 5000)
    assert view["machine"]["disk"]["models_bytes"] == 5100  # the blob once
    blob.unlink()  # the cache is cleaned: the links are dead
    view = rows(tmp_path, picks)
    assert by_id(view)["n"]["problem_code"] == "not_downloaded"
    assert view["machine"]["disk"]["models_bytes"] == 0


def test_the_machine_block_has_the_numbers_for_the_overview_bars(
    tmp_path: Path,
) -> None:
    chat = pick(id="c", backend="omlx", source=str(omlx_folder(tmp_path / "c")))
    embed = pick(
        id="e",
        role="embedding",
        backend="omlx",
        source=str(omlx_folder(tmp_path / "e")),
        mem_gb=None,
        disk_gb=1,
    )
    memory = fit.Memory(64 * GIB, 50.0)
    current = {"chat": (chat, True), "embedding": (embed, False)}
    machine = rows(tmp_path, [chat, embed], memory, current)["machine"]
    assert machine["memory"] == {
        "total_bytes": 64 * GIB,
        "free_bytes": 32 * GIB,
        "free_pct": 50.0,
    }
    assert machine["served"]["chat"] == {
        "pick": "c",
        "mem_gb": 16.0,
        "measured": True,
        "loaded": True,
    }
    assert machine["served"]["embedding"] == {  # estimated from its size, not loaded
        "pick": "e",
        "mem_gb": fit.need_gb(embed, 64.0)[0],
        "measured": False,
        "loaded": False,
    }
    disk = machine["disk"]
    assert disk["path"] == str(tmp_path / "hf" / "hub")  # not created: its parent
    assert disk["total_bytes"] == shutil.disk_usage(tmp_path).total
    assert 0 < disk["free_bytes"] <= disk["total_bytes"]
    assert disk["models_bytes"] == 1002 * 2  # two folders, two files each, no overlap


def test_the_machine_block_when_nothing_is_known_or_served(tmp_path: Path) -> None:
    chat = pick(id="c", backend="omlx", source=str(omlx_folder(tmp_path / "c")))
    machine = rows(tmp_path, [chat], memory=None)["machine"]
    assert machine["memory"] is None
    assert machine["served"] == {"chat": None, "embedding": None}
    assert machine["disk"]["models_bytes"] == 1002
    served = rows(tmp_path, [chat], None, {"chat": (chat, False)})["machine"]["served"]
    assert served["chat"]["mem_gb"] == 16.0 and not served["chat"]["measured"]


def test_the_old_fields_are_still_there(tmp_path: Path) -> None:
    chat = pick(id="c", backend="omlx", source="org/gone")
    view = rows(tmp_path, [chat])
    assert view["memory"] == {"total_gb": 64, "free_pct": 80.0}
    row = view["picks"][0]
    assert {"problem", "fit", "current", "backend_name", "disk_gb"} <= set(row)
    assert set(row["fit"]) == {"verdict", "need_gb", "after_pct", "measured", "reason"}
    json.dumps(view)  # plain JSON all through


@pytest.mark.parametrize("name", ["fits", "estimate"])
def test_the_fit_words_without_a_code(name: str) -> None:
    memory = fit.Memory(64 * GIB, 80.0)
    measured = pick(id="p", backend="omlx", source="a/b")
    estimated = pick(id="q", backend="omlx", source="a/b", measured_ram_gb=128)
    result = fit.check(measured if name == "fits" else estimated, memory)
    assert result.verdict == name and result.code == "" and not result.args


def test_served_memory_is_sane_when_the_macs_memory_is_unknown(tmp_path: Path) -> None:
    folder = str(omlx_folder(tmp_path / "c"))
    # Measured on a 4 GB Mac: with no memory read here that proves nothing.
    small = pick(id="s", backend="omlx", source=folder, measured_ram_gb=4)
    sized = pick(id="d", backend="omlx", source=folder, mem_gb=None, disk_gb=2)
    blank = pick(id="b", backend="omlx", source=folder, mem_gb=None)
    for chosen, gb, measured in (
        (small, 16.0, False),
        (sized, fit.need_gb(sized, 0.0)[0], False),
        (blank, None, False),
    ):
        current = {"chat": (chosen, True)}
        served = rows(tmp_path, [chosen], None, current)["machine"]["served"]
        assert served["chat"]["mem_gb"] == gb, chosen.id
        assert served["chat"]["measured"] is measured, chosen.id
    assert sized.disk_gb and fit.need_gb(sized, 0.0)[0] == pytest.approx(3.8)
