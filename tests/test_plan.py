"""``melo-serve plan`` on fake Macs: every probe is a fake and no file of this Mac is read."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from melo_serve import catalog, cli, fit, paths, plan, settings
from melo_serve.adapters import default_adapters
from melo_serve.fit import GIB

FIXTURE = Path(__file__).parent / "fixtures" / "plan.v1.json"
EMBED = "model:qwen3-embedding-0.6b-omlx"
EMBED_BYTES = 1_200_000_000  # disk_gb is decimal gigabytes
EMBED_REPO = "models--Qwen--Qwen3-Embedding-0.6B"
QWEN4_ID, GLIMMER_ID = "qwen4-35b-a3b-omlx", "muse-glimmer-1.5-30b-omlx"
FLASH_ID = "qwen3.8-flash-next-splash"
QWEN4 = f"model:{QWEN4_ID}"
QWEN4_REPO = "models--mlx-community--Qwen4-35B-A3B-oQ4e-mtp"
GLIMMER_REPO = "models--mlx-community--Muse-Glimmer-1.5-30B-MLX-4bit"


def mac(**changes: Any) -> plan.Machine:
    values: dict[str, Any] = {
        "chip": "Apple M5 Max", "arch": "arm64", "ram_gb": 128, "macos": "27.2",
        "macos_build": "TEST1", "free_gb": 80.0, "hf_home": "~/hf",
        "hf_home_from": "env", "homebrew": True,
    }  # fmt: skip
    return plan.Machine(**{**values, **changes})


def make_plan(
    tmp: Path,
    machine: plan.Machine,
    prep: Callable[[Path], None] | None,
    free_pct: float = 80.0,
    omlx_command: str = "bin/omlx",
    no_hub: bool = False,  # picks whose files `get` cannot download
    chosen: str = "",
) -> dict[str, Any]:
    """The plan for *machine*; the backends and the cache live in *tmp*."""
    hf = tmp / "hf"
    (tmp / "bin").mkdir(parents=True)
    if prep:
        prep(tmp)
    config = settings.from_dict(
        {
            "hf_home": str(hf),
            "backends": {
                "splash": {"command": [str(tmp / "bin/splash")], "models_dir": str(tmp / "splash")},
                "omlx": {"command": [str(tmp / omlx_command)]},
            },
        }
    )  # fmt: skip
    memory = fit.Memory(total_bytes=(machine.ram_gb or 0) * GIB, free_pct=free_pct)
    picks = catalog.load(tmp / "none.toml")
    if no_hub:
        picks = catalog.Catalog(dataclasses.replace(p, hub=()) for p in picks.all())
    adapters = default_adapters()
    return plan.build(machine, memory, picks, adapters, config, chosen)


def omlx_says(version: str) -> Callable[[Path], None]:
    """An installed oMLX of *version* (``""``: it does not say)."""

    def prep(tmp: Path) -> None:
        omlx = tmp / "bin/omlx"
        omlx.write_text(
            f"#!/bin/sh\necho omlx {version}\n" if version else "#!/bin/sh\n"
        )
        omlx.chmod(0o755)

    return prep


def whole_model(tmp: Path, repo: str) -> None:
    snapshot = tmp / "hf/hub" / repo / "snapshots/rev"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    (snapshot / "model.safetensors").write_bytes(b"")
    (snapshot.parents[1] / "refs").mkdir()
    (snapshot.parents[1] / "refs/main").write_text("rev")


def part_of_a_model(tmp: Path, repo: str) -> None:
    blobs = tmp / "hf/hub" / repo / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc").write_bytes(b"x" * 1000)


def omlx_installed_qwen4_done_embed_cut_short(tmp: Path) -> None:
    omlx_says("0.8.9")(tmp)
    whole_model(tmp, QWEN4_REPO)
    part_of_a_model(tmp, EMBED_REPO)


CASES: list[dict[str, Any]] = [
    {"id": "32 GB: Qwen4 on oMLX", "mac": {"ram_gb": 32}, "pick": QWEN4_ID,
     "states": {"backend:omlx": "todo", QWEN4: "todo", EMBED: "todo"},
     "alternatives": [GLIMMER_ID]},
    {"id": "16 GB: no chat model fits", "mac": {"ram_gb": 16}, "pick": None,
     "reason": "needs 32 GB"},
    {"id": "24 GB: no chat model fits", "mac": {"ram_gb": 24}, "pick": None,
     "reason": "needs 32 GB"},
    {"id": "128 GB: every model fits the Mac", "mac": {}, "pick": QWEN4_ID,
     "fit": "estimate", "alternatives": [GLIMMER_ID, FLASH_ID]},
    {"id": "128 GB with little free memory: the same pick, another verdict", "mac": {},
     "free_pct": 10.0, "pick": QWEN4_ID, "fit": "too_big"},
    {"id": "macOS 15: the 15 DMG", "mac": {"ram_gb": 48, "macos": "15.6"},
     "pick": QWEN4_ID, "file": "oMLX-0.8.9-macos15-sequoia.dmg", "hint": ""},
    {"id": "macOS 26.3 is too old for Splash", "mac": {"macos": "26.3"},
     "pick": QWEN4_ID, "alternatives": [GLIMMER_ID], "hint": ""},
    {"id": "no Homebrew: no Splash, and a hint", "mac": {"homebrew": False},
     "pick": QWEN4_ID, "hint": "Installing Homebrew would allow Qwen3.8 Flash-Next"},
    {"id": "low disk", "mac": {"ram_gb": 32, "free_gb": 20.0}, "pick": QWEN4_ID,
     "enough_disk": False},
    {"id": "a backend, a model and part of a model are there", "mac": {"ram_gb": 32},
     "prep": omlx_installed_qwen4_done_embed_cut_short, "pick": QWEN4_ID,
     "states": {"backend:omlx": "done", QWEN4: "done", EMBED: "partial"},
     "download": EMBED_BYTES - 1000},
    {"id": "Intel", "mac": {"arch": "x86_64"}, "pick": None, "reason": "Intel"},
    {"id": "8 GB", "mac": {"ram_gb": 8}, "pick": None, "reason": "needs 32 GB"},
    {"id": "macOS 14", "mac": {"macos": "14.7"}, "pick": None, "reason": "too old"},
]  # fmt: skip


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_plan_for_a_fake_mac(tmp_path: Path, case: dict[str, Any]) -> None:
    result = make_plan(
        tmp_path, mac(**case["mac"]), case.get("prep"), case.get("free_pct", 80.0)
    )
    assert (result["pick"] or {}).get("id") == case["pick"]
    assert result["supported"] is (case["pick"] is not None)
    if "fit" in case:
        assert result["pick"]["fit"] == case["fit"]
    assert case.get("reason", "") in result["reason"]
    assert bool(result["reason"]) is (case["pick"] is None)
    if "hint" in case:
        assert result["reason_hint"].startswith(case["hint"])
        assert bool(result["reason_hint"]) is bool(case["hint"])
    states = {i["id"]: i["state"] for i in result["items"]}
    if "states" in case:
        assert states == case["states"]
    if case["pick"] is None:
        assert result["items"] == [] and result["alternatives"] == []
    else:
        assert f"model:{case['pick']}" in states
        todo = [i for i in result["items"] if i["state"] != "done"]
        assert result["download_bytes"] == case.get(
            "download", sum(i["size_bytes"] for i in todo)
        )
        assert result["enough_disk"] is case.get("enough_disk", True)
    if "alternatives" in case:
        assert [a["id"] for a in result["alternatives"]] == case["alternatives"]
    if "file" in case:
        omlx = next(i for i in result["items"] if i["id"] == "backend:omlx")
        assert omlx["file"] == case["file"] and len(omlx["sha256"]) == 64
    assert "This Mac:" in plan.render(result, {"splash": "Splash", "omlx": "oMLX"})


def types(value: dict[str, Any]) -> dict[str, str]:
    return {key: type(item).__name__ for key, item in value.items()}


def test_plan_keeps_to_the_published_example(tmp_path: Path) -> None:
    """localmelo's contract test loads the same file: its keys and types must not drift."""
    example = json.loads(FIXTURE.read_text())
    real = make_plan(tmp_path, mac(), omlx_installed_qwen4_done_embed_cut_short)
    assert real["schema"] == example["schema"] == plan.SCHEMA
    assert types(real) == types(example)
    for part in ("machine", "pick"):
        assert types(real[part]) == types(example[part])
    allowed: dict[str, str] = {}
    for item in example["items"]:
        allowed |= types(item)
    assert any("cached_bytes" in i for i in real["items"])
    for item in real["items"]:
        assert types(item).items() <= allowed.items()
        assert {
            "id",
            "kind",
            "name",
            "via",
            "size_bytes",
            "dest",
            "state",
        } <= item.keys()
    assert types(real["alternatives"][0]) == types(example["alternatives"][0])


def test_a_backend_already_there_shows_where_it_was_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    command = "user/Applications/oMLX.app/Contents/MacOS/omlx-cli"

    def app_installed(tmp: Path) -> None:
        (tmp / command).parent.mkdir(parents=True)
        (tmp / command).write_text("#!/bin/sh\necho omlx 0.8.9\n")
        (tmp / command).chmod(0o755)

    result = make_plan(tmp_path, mac(), app_installed, omlx_command=command)
    omlx = next(i for i in result["items"] if i["id"] == "backend:omlx")
    assert (omlx["state"], omlx["dest"]) == ("done", "~/Applications/oMLX.app")


def test_a_pick_get_cannot_finish_is_recommended_only_when_its_model_is_here(
    tmp_path: Path,
) -> None:
    result = make_plan(tmp_path / "a", mac(), None, no_hub=True)
    assert result["pick"]["id"] == QWEN4_ID
    assert {a["backend"] for a in result["alternatives"]} == {"omlx"}
    models = [i for i in result["items"] if i["kind"] == "model"]
    assert {i["backend"] for i in models} == {"omlx"}

    def has_the_model(root: Path) -> None:
        source = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS"
        (root / "splash" / source).mkdir(parents=True)
        (root / "splash" / source / "model.gguf").write_bytes(b"x")

    result = make_plan(
        tmp_path / "b", mac(), has_the_model, no_hub=True, chosen=FLASH_ID
    )
    assert result["pick"]["id"] == FLASH_ID


def test_another_pick_is_planned_with_its_own_items_and_the_first_is_an_alternative(
    tmp_path: Path,
) -> None:
    result = make_plan(tmp_path / "a", mac(), None, chosen=FLASH_ID)
    assert result["pick"]["id"] == FLASH_ID
    assert {f"model:{FLASH_ID}", "backend:splash"} <= {i["id"] for i in result["items"]}
    assert result["alternatives"][0]["id"] == QWEN4_ID
    result = make_plan(tmp_path / "b", mac(ram_gb=32), None, chosen=FLASH_ID)
    assert result["supported"] is False and "cannot be set up" in result["reason"]


def test_each_choice_has_a_line_and_the_size_still_to_download(tmp_path: Path) -> None:
    def some_of_glimmer(tmp: Path) -> None:
        part_of_a_model(tmp, GLIMMER_REPO)

    result = make_plan(tmp_path / "a", mac(), some_of_glimmer)
    assert result["pick"]["summary"] == "fast"
    sizes = {i["id"]: i["size_bytes"] for i in result["items"]}
    assert sizes[QWEN4] == 35_200_000_000  # the repo's 35,221,034,500 bytes
    assert result["alternatives"] == [
        {
            "id": GLIMMER_ID,
            "name": "Muse Glimmer 1.5 30B",
            "backend": "omlx",
            "summary": "stronger at long tasks, slower",
            "size_bytes": 19_500_000_000 - 1000,
            "fit": "estimate",
        },
        {
            "id": FLASH_ID,
            "name": "Qwen3.8 Flash-Next",
            "backend": "splash",  # Splash itself is not counted
            "summary": "fastest; best run alone",
            "size_bytes": 78_400_000_000,
            "fit": "too_big",
        },
    ]

    def all_of_glimmer(tmp: Path) -> None:
        whole_model(tmp, GLIMMER_REPO)

    result = make_plan(tmp_path / "b", mac(), all_of_glimmer)
    assert result["alternatives"][0]["size_bytes"] == 0


@pytest.mark.parametrize(
    ("ram", "free", "pick", "verdict", "others"),
    [
        (32, 60.0, QWEN4_ID, "too_big", [(GLIMMER_ID, "too_big")]),
        (32, 70.0, QWEN4_ID, "too_big", [(GLIMMER_ID, "alone")]),
        (32, 80.0, QWEN4_ID, "alone", [(GLIMMER_ID, "alone")]),
        (48, 50.0, QWEN4_ID, "too_big", [(GLIMMER_ID, "alone")]),
        (48, 70.0, QWEN4_ID, "alone", [(GLIMMER_ID, "alone")]),
        (128, 70.0, QWEN4_ID, "estimate",
         [(GLIMMER_ID, "estimate"), (FLASH_ID, "too_big")]),
    ],
)  # fmt: skip
def test_a_busy_mac_gets_the_same_model_and_fit_says_whether_it_loads_now(
    tmp_path: Path,
    ram: int,
    free: float,
    pick: str,
    verdict: str,
    others: list[tuple[str, str]],
) -> None:
    result = make_plan(tmp_path, mac(ram_gb=ram), None, free)
    assert (result["pick"]["id"], result["pick"]["fit"]) == (pick, verdict)
    assert [(a["id"], a["fit"]) for a in result["alternatives"]] == others
    models = [i["id"] for i in result["items"] if i.get("role") == "chat"]
    assert models == [f"model:{pick}"]


def test_a_chosen_model_stays_chosen_when_it_does_not_load_now(tmp_path: Path) -> None:
    result = make_plan(tmp_path, mac(ram_gb=32), None, 70.0, chosen=QWEN4_ID)
    assert (result["pick"]["id"], result["pick"]["fit"]) == (QWEN4_ID, "too_big")


BOTH = "Qwen4 35B-A3B and Muse Glimmer 1.5 30B"
RELEASES = "https://github.com/jundot/omlx/releases"


@pytest.mark.parametrize(
    ("version", "ram", "pick", "others", "reason", "to", "names"),
    [
        ("0.7.3", 32, None, [], "No model runs on this Mac with oMLX 0.7.3.",
         "0.8.8", BOTH),
        ("0.8.5", 32, QWEN4_ID, [], "", "0.8.8", "Muse Glimmer 1.5 30B"),
        ("0.8.7", 32, QWEN4_ID, [], "", "0.8.8", "Muse Glimmer 1.5 30B"),
        ("0.8.8", 32, QWEN4_ID, [GLIMMER_ID], "", "", ""),
        ("0.7.3", 128, FLASH_ID, [], "", "0.8.8", BOTH),
        ("", 32, None, [],
         "No model runs on this Mac with oMLX: its version could not be read.",
         "0.8.8", BOTH),
        ("", 128, FLASH_ID, [], "", "0.8.8", BOTH),
    ],
    ids=["0.7.3", "0.8.5", "0.8.7", "0.8.8", "0.7.3, 128 GB", "no version",
         "no version, 128 GB"],
)  # fmt: skip
def test_an_installed_omlx_too_old_for_a_model_is_said_and_the_model_left_out(
    tmp_path: Path,
    version: str,
    ram: int,
    pick: str | None,
    others: list[str],
    reason: str,
    to: str,
    names: str,
) -> None:
    result = make_plan(tmp_path, mac(ram_gb=ram), omlx_says(version))
    assert (result["pick"] or {}).get("id") == pick
    assert result["supported"] is (pick is not None)
    assert [a["id"] for a in result["alternatives"]] == others
    assert result["reason"] == reason
    where = paths.tilde(tmp_path / "bin/omlx")
    hint = (
        f"Updating oMLX {version} ({where}) to {to} or later ({RELEASES}) "
        f"would allow {names}."
    )
    if not version:
        hint = (
            f"oMLX ({where}) cannot be used for {names}: its version could not be "
            f"read, and {to} or later is needed ({RELEASES})."
        )
    assert result["reason_hint"] == (hint if to else "")
    assert not to or hint in plan.render(result, {"splash": "Splash", "omlx": "oMLX"})


def test_a_chosen_model_the_installed_omlx_cannot_run_says_why(tmp_path: Path) -> None:
    result = make_plan(tmp_path, mac(), omlx_says("0.7.3"), chosen=QWEN4_ID)
    assert result["supported"] is False and "cannot be set up" in result["reason"]
    assert result["reason_hint"].startswith("Updating oMLX 0.7.3 (")


@pytest.mark.parametrize(
    ("macos", "file", "size", "sha256"),
    [
        (15, "oMLX-0.8.9-macos15-sequoia.dmg", 393522131,
         "9ba54443d82b6180d3396eb689c098b026a9b15b1eb599d884a0698dd8b8f412"),
        (27, "oMLX-0.8.9-macos26-27.dmg", 405651272,
         "a8d48a76ebf0253cea0bbca61ebe8d3c39af0c19877b63ffca7676080a6264f9"),
    ],
)  # fmt: skip
def test_the_pinned_omlx_is_0_8_9(
    macos: int, file: str, size: int, sha256: str
) -> None:
    how = default_adapters()["omlx"].install_plan((macos, 0))
    assert how is not None and len(sha256) == 64
    assert (how.version, how.file, how.size_bytes, how.sha256) == (
        "0.8.9", file, size, sha256,
    )  # fmt: skip
    assert how.url == f"https://github.com/jundot/omlx/releases/download/v0.8.9/{file}"


def test_a_pick_that_does_not_exist_is_one_line(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["plan", "--pick", "nosuch"]) == 2
    assert capsys.readouterr().err.startswith("melo-serve: no pick is called")
