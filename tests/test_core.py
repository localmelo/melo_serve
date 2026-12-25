"""Settings, the catalog, the fit check, launch lines and the login plist."""

from __future__ import annotations

import os
import plistlib
import subprocess
from pathlib import Path

import pytest

from melo_serve import catalog, cli, fit, launchd, paths, settings
from melo_serve.adapters import OmlxAdapter, SplashAdapter
from melo_serve.adapters.splash import _prepared_files
from melo_serve.catalog import pick_from_dict


def test_settings_file_then_overrides(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text('port = 8330\nidle_release = "10m"\n[picks]\nchat = "27b"\n')
    loaded = settings.load(
        path, ["port=8322", "drain=5s", "backends.splash.command=~/bin/splash -v"]
    )
    assert (loaded.port, loaded.idle_release_s, loaded.drain_s, loaded.chat) == (
        8322,
        600,
        5,
        "27b",
    )
    command = loaded.backend("splash").command
    assert command[1:] == ("-v",) and not command[0].startswith("~")
    for bad in (["idle_release=soon"], ["host=0.0.0.0"], ["min_pct=40"], ["nope=1"]):
        with pytest.raises(settings.SettingsError):
            settings.load(path, bad)


def test_catalog_names_and_local_picks(tmp_path: Path) -> None:
    local = tmp_path / "picks.toml"
    local.write_text(
        '[[pick]]\nid = "qwen3.8-flash-next-splash"\nrole = "chat"\nbackend = "splash"\n'
        'source = "me/x:Q8"\naliases = ["fn"]\n\n'
        '[[pick]]\nid = "mine"\nrole = "embedding"\nbackend = "omlx"\nsource = "~/m"\n'
    )
    picks = catalog.load(local)
    # This Mac's entry replaces the built-in one.
    assert picks.resolve(" FN ").source == "me/x:Q8"
    assert picks.resolve("Qwen4-35B-A3B-oQ4e-mtp").short == "qwen4"
    assert picks.resolve("mine").role == "embedding"
    with pytest.raises(catalog.UnknownPick) as unknown:
        picks.resolve("glimer")
    assert "glimmer" in unknown.value.suggestions


def test_the_built_in_picks(tmp_path: Path) -> None:
    picks = catalog.load(tmp_path / "none.toml")
    chats = [
        (p.id, p.short, p.name, p.backend, p.source, p.summary, p.disk_gb, p.mem_gb,
         p.min_ram_gb, p.min_backend_version)
        for p in picks.for_role("chat")
    ]  # fmt: skip
    assert chats[:2] == [
        ("qwen4-35b-a3b-omlx", "qwen4", "Qwen4 35B-A3B", "omlx",
         "mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "fast", 35.2, 22.4, 32, "0.8.5"),
        ("muse-glimmer-1.5-30b-omlx", "glimmer", "Muse Glimmer 1.5 30B", "omlx",
         "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit",
         "stronger at long tasks, slower", 19.5, 20.0, 32, "0.8.8"),
    ]  # fmt: skip
    assert [c[0] for c in chats[2:]] == ["qwen3.8-flash-next-splash"]
    for pick in picks.for_role("chat")[:2]:
        assert pick.caps == ("tools", "vision", "reasoning")
        assert pick.measured_ram_gb is None
        assert pick.served_name == pick.source.partition("/")[2]
    assert [p.id for p in picks.for_role("embedding")] == ["qwen3-embedding-0.6b-omlx"]


@pytest.mark.parametrize("name", ["qwen4", "glimmer"])
def test_a_32_gb_mac_is_not_told_that_a_recommended_model_does_not_fit(
    tmp_path: Path, name: str
) -> None:
    pick = catalog.load(tmp_path / "none.toml").resolve(name)
    checked = fit.check(pick, fit.Memory(32 * fit.GIB, 80))
    assert (checked.verdict, checked.measured) == (fit.ALONE, False)


NO_BACKENDS = [  # nothing of this Mac is found or started
    "-X", "backends.omlx.command=/nonexistent/omlx",
    "-X", "backends.splash.command=/nonexistent/splash",
    "-X", "port=0",
]  # fmt: skip


@pytest.mark.parametrize(
    "command", [["plan"], ["list"], ["up", "-f"]], ids=["plan", "list", "up"]
)
@pytest.mark.parametrize(
    ("entry", "says"),
    [
        ('id = "mine"\nrole = "chat"\nbackend = "omlx"\nsource = "me/x"\n'
         'aliases = ["embed"]\n', "the name 'embed' belongs to both"),
        ('id = "qwen3-8b-omlx"\nmin_ram_gb = 16\n', "picks.toml: role is missing"),
    ],
    ids=["a name taken twice", "a removed pick, changed in part"],
)  # fmt: skip
def test_a_picks_file_that_cannot_be_used_is_one_line(
    capsys: pytest.CaptureFixture[str], command: list[str], entry: str, says: str
) -> None:
    paths.ensure_home()
    paths.local_picks_path().write_text(f"[[pick]]\n{entry}")
    assert cli.main([*NO_BACKENDS, *command]) == 2
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 1 and lines[0].startswith("melo-serve: ") and says in lines[0]


@pytest.mark.parametrize(
    "gone", ["qwen3-8b-omlx", "8b", "qwen3-4b-omlx", "qwen3.8-27b-splash", "27b"]
)
def test_planning_a_removed_pick_is_one_line(
    capsys: pytest.CaptureFixture[str], gone: str
) -> None:
    assert cli.main([*NO_BACKENDS, "plan", "--pick", gone]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"melo-serve: no pick is called '{gone}'.")
    assert len(captured.err.splitlines()) == 1


@pytest.mark.parametrize(
    ("free_pct", "freeing_gb", "verdict"),
    [(80, 0, fit.FITS), (40, 0, fit.ALONE), (12, 0, fit.TOO_BIG), (12, 20, fit.ALONE)],
)
def test_fit_verdicts(free_pct: float, freeing_gb: float, verdict: str) -> None:
    pick = pick_from_dict(
        {
            "id": "p",
            "role": "chat",
            "backend": "splash",
            "source": "a/b:c",
            "mem_gb": 16,
            "measured_ram_gb": 64,
        }
    )
    assert (
        fit.check(
            pick, fit.Memory(64 * fit.GIB, free_pct), freeing_gb=freeing_gb
        ).verdict
        == verdict
    )


def test_fit_estimates_what_was_not_measured_here() -> None:
    pick = pick_from_dict(
        {"id": "p", "role": "chat", "backend": "omlx", "source": "a/b", "disk_gb": 4}
    )
    result = fit.check(pick, fit.Memory(64 * fit.GIB, 80))
    assert result.verdict == fit.ESTIMATE and result.need_gb == pytest.approx(6.1)
    # An estimate does not lift the floor: below it, other heavy work waits.
    assert fit.check(pick, fit.Memory(64 * fit.GIB, 20)).verdict == fit.ALONE


def test_launch_lines(tmp_path: Path) -> None:
    hf = tmp_path / "hf"
    snapshot = hf / "hub/models--org--emb/snapshots/abc"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    index = '{"weight_map": {"a": "model-1.safetensors", "b": "model-1.safetensors"}}'
    (snapshot / "model.safetensors.index.json").write_text(index)
    (hf / "hub/models--org--emb/refs").mkdir()
    (hf / "hub/models--org--emb/refs/main").write_text("abc")
    config = settings.from_dict({"hf_home": str(hf), "idle_release": "10m"})

    chat = pick_from_dict(
        {
            "id": "c",
            "role": "chat",
            "backend": "splash",
            "source": "org/m:Q4",
            "served_name": "M",
        }
    )
    line = SplashAdapter().launch(
        chat, port=5000, key="k", workdir=tmp_path, settings=config
    )
    assert line.argv[:4] == ("splash", "serve", "--model", "org/m:Q4")
    assert {"--offline", "--announce-served-name", "--no-webui", "600s"} <= set(
        line.argv
    )
    assert line.argv[line.argv.index("--served-model-name") + 1] == "M"
    assert line.env["SPLASH_API_KEY"] == "k" and "k" not in line.argv
    assert "not downloaded" in SplashAdapter().installed(chat, config)

    embed = pick_from_dict(
        {
            "id": "e",
            "role": "embedding",
            "backend": "omlx",
            "source": "org/emb",
            "served_name": "E",
        }
    )
    # A download cut short: the index is there, its shard is not.
    assert "1 of 1 weight files" in OmlxAdapter().installed(embed, config)
    (snapshot / "model-1.safetensors").write_bytes(b"")
    assert OmlxAdapter().installed(embed, config) == ""
    line = OmlxAdapter().launch(
        embed, port=5001, key="k", workdir=tmp_path / "w", settings=config
    )
    assert (
        line.env["OMLX_PORT"],
        line.env["OMLX_API_KEY"],
        line.env["OMLX_HF_CACHE_ENABLED"],
    ) == ("5001", "k", "0")
    assert (tmp_path / "w/models/E").resolve() == snapshot.resolve()


def test_login_service_plist() -> None:
    plist = plistlib.loads(launchd.render(["/x/melo-serve", "up", "-f"]))
    assert plist["Label"] == "ai.localmelo.melo_serve"
    assert (
        plist["KeepAlive"] == {"SuccessfulExit": False} and plist["RunAtLoad"] is True
    )
    assert plist["ProgramArguments"] == ["/x/melo-serve", "up", "-f"]
    assert plist["EnvironmentVariables"][launchd.ENV] == "1"


def test_install_is_safe_to_run_again(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[str] = []
    loaded = False

    def launchctl(*args: str) -> subprocess.CompletedProcess[str]:
        nonlocal loaded
        calls.append(args[0])
        if args[0] == "bootstrap":
            loaded = True
        elif args[0] == "bootout":
            loaded = False
        return subprocess.CompletedProcess(
            args, 0 if loaded or args[0] != "print" else 113, "", ""
        )

    monkeypatch.setattr(launchd, "_launchctl", launchctl)
    monkeypatch.setattr(  # the daemon is up once launchd has the plist
        cli.Client, "running", lambda self: launchd.plist_path().exists()
    )

    def install() -> list[str]:
        calls.clear()
        assert cli.main(["install"]) == 0
        return capsys.readouterr().out.splitlines()

    assert install() == ["installed ai.localmelo.melo_serve (starts at login)"]
    assert install() == ["already installed, skipped"]
    assert "bootout" not in calls and "bootstrap" not in calls
    monkeypatch.setenv("HF_HOME", "/elsewhere/hf")
    [line] = install()
    assert line.startswith("updated") and "restarted" in line
    assert "/elsewhere/hf" in launchd.plist_path().read_text()


def _splash_prepared(tmp_path: Path) -> tuple[Path, Path]:
    """Splash's layout in temp dirs: ``models/org/m:Q4`` is a link to a folder under
    ``resolved/``, whose entries are links to blobs of a cache; returns (link, blob)."""
    blob = tmp_path / "cache" / "blobs" / "abc"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"gguf")
    folder = tmp_path / "resolved" / "abc"
    folder.mkdir(parents=True)
    (folder / "m-Q4.gguf").symlink_to(blob)
    (folder / "mmproj.gguf").symlink_to(blob)
    link = tmp_path / "models" / "org" / "m:Q4"
    link.parent.mkdir(parents=True)
    link.symlink_to(folder)
    return link, blob


def test_a_splash_folder_of_dead_links_is_not_downloaded(tmp_path: Path) -> None:
    link, blob = _splash_prepared(tmp_path)
    pick = pick_from_dict(
        {"id": "c", "role": "chat", "backend": "splash", "source": "org/m:Q4"}
    )
    config = settings.from_dict(
        {
            "hf_home": str(tmp_path / "hf"),  # an empty cache
            "backends": {"splash": {"models_dir": str(tmp_path / "models")}},
        }
    )
    assert SplashAdapter().installed(pick, config) == ""  # the files are there
    blob.unlink()  # the cache was cleaned: the folder is left, its links lead nowhere
    assert link.resolve().is_dir()
    assert "not downloaded" in SplashAdapter().installed(pick, config)
    link.unlink()  # a link to nothing, and no folder at all
    assert "not downloaded" in SplashAdapter().installed(pick, config)
    folder = tmp_path / "models" / "org" / "m:Q4"
    folder.mkdir()  # an empty folder has nothing to load either
    assert "not downloaded" in SplashAdapter().installed(pick, config)
    (folder / "m-Q4.gguf").write_bytes(b"gguf")  # a copy, not a link
    assert SplashAdapter().installed(pick, config) == ""


def test_omlx_snapshot_with_dead_blob_links_is_not_downloaded(tmp_path: Path) -> None:
    hf = tmp_path / "hf"
    store = hf / "hub/models--org--emb"
    snapshot = store / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (store / "refs").mkdir()
    (store / "refs" / "main").write_text("abc")
    (store / "blobs").mkdir()
    for name in ("config.json", "model.safetensors"):
        (store / "blobs" / name).write_bytes(b"{}")
        (snapshot / name).symlink_to(store / "blobs" / name)
    embed = pick_from_dict(
        {"id": "e", "role": "embedding", "backend": "omlx", "source": "org/emb"}
    )
    config = settings.from_dict({"hf_home": str(hf)})
    assert OmlxAdapter().installed(embed, config) == ""
    (store / "blobs" / "model.safetensors").unlink()  # weights deleted, links stay
    assert "weight" in OmlxAdapter().installed(embed, config)
    (store / "blobs" / "config.json").unlink()
    assert "config.json" in OmlxAdapter().installed(embed, config)


def test_a_splash_link_to_a_folder_of_files_counts_and_finder_litter_does_not(
    tmp_path: Path,
) -> None:
    pick = pick_from_dict(
        {"id": "c", "role": "chat", "backend": "splash", "source": "org/m:Q4"}
    )
    config = settings.from_dict(
        {
            "hf_home": str(tmp_path / "hf"),
            "backends": {"splash": {"models_dir": str(tmp_path / "models")}},
        }
    )
    weights = tmp_path / "resolved" / "weights"  # a folder of real files
    weights.mkdir(parents=True)
    (weights / "m-Q4.gguf").write_bytes(b"gguf")
    prepared = tmp_path / "models" / "org" / "m:Q4"
    prepared.mkdir(parents=True)
    installed = SplashAdapter().installed
    (prepared / ".DS_Store").write_bytes(b"x")
    assert "not downloaded" in installed(pick, config)  # only litter
    (prepared / "weights").symlink_to(weights)  # a link to a folder, not to a file
    assert installed(pick, config) == ""
    (prepared / "back").symlink_to(prepared)  # a link loop does not hang or count out
    assert installed(pick, config) == ""
    (weights / "m-Q4.gguf").unlink()
    assert "not downloaded" in installed(pick, config)  # the link leads to nothing
    (weights / "m-Q4.gguf").write_bytes(b"gguf")
    (prepared / "gone.gguf").symlink_to(tmp_path / "nowhere")  # one dead link
    assert "not downloaded" in installed(pick, config)


def test_a_splash_link_up_to_the_root_or_above_does_not_count_other_picks_files(
    tmp_path: Path,
) -> None:
    pick = pick_from_dict(
        {"id": "c", "role": "chat", "backend": "splash", "source": "org/m:Q4"}
    )
    config = settings.from_dict(
        {
            "hf_home": str(tmp_path / "hf"),
            "backends": {"splash": {"models_dir": str(tmp_path / "models")}},
        }
    )
    org = tmp_path / "models" / "org"
    other = org / "other:Q8"  # another pick's folder, with its own file
    other.mkdir(parents=True)
    (other / "other.gguf").write_bytes(b"gguf")
    prepared = org / "m:Q4"
    prepared.mkdir()
    (prepared / "up").symlink_to("..")  # the folder above: holds the other pick
    (prepared / "org").symlink_to(org)  # models/org
    (prepared / "self").symlink_to(prepared)  # the folder itself
    installed = SplashAdapter().installed
    assert "not downloaded" in installed(pick, config)  # only links up, no file
    (prepared / "m-Q4.gguf").write_bytes(b"gguf")
    assert installed(pick, config) == ""
    # A link into a folder of the cache outside the models folder is the normal layout:
    # it is followed, next to the links up that are not.
    cache = tmp_path / "cache" / "snapshot"
    cache.mkdir(parents=True)
    (cache / "mmproj.gguf").write_bytes(b"gguf")
    (prepared / "cache").symlink_to(cache)
    # The other pick's file is not counted as this pick's.
    assert sorted(_prepared_files(prepared)) == sorted(
        [(prepared / "m-Q4.gguf").resolve(), (cache / "mmproj.gguf").resolve()]
    )


def test_a_splash_link_straight_to_the_root_is_skipped_not_walked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = tmp_path / "models" / "org" / "m:Q4"
    prepared.mkdir(parents=True)
    (prepared / "m-Q4.gguf").write_bytes(b"gguf")
    (prepared / "root").symlink_to("/")
    link = str(prepared / "root")
    real_walk = os.walk

    def guarded_walk(top, *args, **kwargs):  # fails fast instead of walking all of /
        for item in real_walk(top, *args, **kwargs):
            if item[0].startswith(link + os.sep):
                raise AssertionError("walked into the link to /")
            yield item

    monkeypatch.setattr(os, "walk", guarded_walk)
    assert _prepared_files(prepared) == [(prepared / "m-Q4.gguf").resolve()]


def test_a_splash_folder_that_cannot_be_read_is_not_prepared(tmp_path: Path) -> None:
    prepared = tmp_path / "models" / "org" / "m:Q4"
    (prepared / "sub").mkdir(parents=True)
    (prepared / "m-Q4.gguf").write_bytes(b"gguf")
    (prepared / "sub" / "part.gguf").write_bytes(b"gguf")
    assert len(_prepared_files(prepared)) == 2
    (prepared / "sub").chmod(0)  # listing it fails; the file beside it is fine
    try:
        if os.access(prepared / "sub", os.R_OK):
            pytest.skip("permissions are not enforced here")
        assert _prepared_files(prepared) == []
    finally:
        (prepared / "sub").chmod(0o755)
