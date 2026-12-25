"""Splash: one model per process, with its DFlash2 draft; no embeddings.

The process serves the model it was started with, so a switch restarts it. It
answers to the served name (``--announce-served-name``), requires the key on every
route but ``/health`` and ``/ready``, and frees its weights after
``--idle-release`` without requests.
"""

from __future__ import annotations

import os
import re
import signal
from collections import Counter
from collections.abc import Iterable
from fnmatch import fnmatchcase
from pathlib import Path

from melo_serve.adapters.base import (
    Adapter,
    InstallPlan,
    Launch,
    Problem,
    listed_length,
    snapshot_files,
)
from melo_serve.catalog import HubRepo, Pick
from melo_serve.settings import Settings

MODELS_DIR = "~/Library/Application Support/Splash/models"


SHARD = re.compile(
    r"^(.+)-\d{5}-of-(\d{5})\.gguf$"
)  # a split GGUF: name-00001-of-00002


def _shards_whole(names: Iterable[str]) -> bool:
    """Whether each split GGUF among *names* has all its parts."""
    parts = Counter(m.groups() for n in names if (m := SHARD.match(n)))
    return all(count == int(total) for (_, total), count in parts.items())


def _in_cache(repo: HubRepo, hf_home: str) -> bool:
    """Whether the cache has all of *repo*'s files that the pick needs.

    With a file list, each pattern must match a file, and no split GGUF may lack a part
    (a pattern such as ``IQ3_XXS/*`` cannot say how many files it should match). Without
    one the Hub's own list is not at hand, so a snapshot with files is taken as whole.
    A link to a missing blob never counts.
    """
    files = snapshot_files(repo, hf_home)
    if not files or not all(p.exists() for p in files.values()):
        return False
    found = all(any(fnmatchcase(n, pat) for n in files) for pat in repo.files)
    return found and _shards_whole(files)


LITTER = frozenset({".DS_Store"})  # what Finder leaves in a folder; not a model file


def _prepared_files(path: Path) -> list[Path]:
    """The files of Splash's prepared model at *path* (real paths), or none when it
    does not have the files it would load.

    Splash links the model's folder to files in the Hugging Face cache, so the folder
    outlives a deleted cache: every entry (links followed, also to folders) must lead
    to an existing file, and there must be at least one. A link to a missing file
    never counts; Finder litter is ignored; a link loop is walked once; a link to the
    folder itself or to a folder above it (which holds other picks' files) is not
    followed; a folder that cannot be read means the model is not prepared.
    """
    if path.is_file():
        return [path.resolve()]
    if not path.is_dir():
        return []  # missing, or a link to nothing
    top = os.path.realpath(path)
    unreadable: list[OSError] = []
    seen: set[str] = set()
    found: list[Path] = []
    for root, dirs, names in os.walk(path, followlinks=True, onerror=unreadable.append):
        real = os.path.realpath(root)
        if real in seen or (
            root != str(path)
            and (top == real or top.startswith(os.path.join(real, "")))
        ):  # a link back to a folder already walked, or up to the root or above it
            dirs.clear()
            continue
        seen.add(real)
        for name in names:  # files, and links that lead to no folder
            if name in LITTER:
                continue
            if not os.path.isfile(os.path.join(root, name)):
                return []
            found.append(Path(os.path.realpath(os.path.join(root, name))))
    return [] if unreadable else found


class SplashAdapter(Adapter):
    key = "splash"
    name = "Splash"
    default_command = ("splash",)
    known_paths = ("/opt/homebrew/bin/splash",)  # an app's PATH has no Homebrew
    install_hint = "brew install incoai/tap/splash"
    tested_versions = ("1.5.",)
    ready_path = "/ready"

    def install_plan(self, macos: tuple[int, ...]) -> InstallPlan | None:
        if macos < (26, 4):
            return None
        return InstallPlan(
            "homebrew", "1.5.0", 264_000_000, "/opt/homebrew",
            needs_homebrew=True, formula="incoai/tap/splash",
        )  # fmt: skip

    def release_path(self, pick: Pick) -> str:
        return "/v1/memory/release"

    def context_path(self) -> str:
        return "/v1/models"

    def context_length(self, reply: object, pick: Pick) -> int | None:
        """``context_length`` of the entry named *pick*'s served name in Splash's
        ``{"data": [...]}``: the limit it runs the model with."""
        return listed_length(reply, "data", pick.served_name, "context_length")

    def _models(self, settings: Settings) -> Path:
        return Path(settings.backend(self.key).models_dir or MODELS_DIR).expanduser()

    def diagnose(self, pick: Pick, settings: Settings) -> Problem | None:
        repo, sep, variant = pick.source.partition(":")
        if "/" not in repo or (sep and not variant):
            return Problem("bad_source", f"{pick.source!r} is not OWNER/REPO[:VARIANT]")
        if _prepared_files(self._models(settings) / pick.source):
            return None
        # Splash prepares its model from a complete cache, with links and no second copy.
        home = settings.resolved_hf_home()
        repos = self.hub_files(pick)
        if repos and all(_in_cache(r, home) for r in repos):
            return None
        return Problem(
            "not_downloaded", "not downloaded yet (Splash has not prepared it)"
        )

    def model_files(self, pick: Pick, settings: Settings) -> list[Path]:
        if self.diagnose(pick, settings):
            return []
        prepared = _prepared_files(self._models(settings) / pick.source)
        if prepared:
            return prepared
        home = settings.resolved_hf_home()
        return [
            p.resolve()
            for repo in self.hub_files(pick)
            for p in (snapshot_files(repo, home) or {}).values()
        ]

    def launch(
        self, pick: Pick, *, port: int, key: str, workdir: Path, settings: Settings
    ) -> Launch:
        idle = settings.idle_release_s
        argv = (
            *self.command(settings),
            "serve",
            "--model",
            pick.source,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--no-webui",
            "--served-model-name",
            pick.served_name,
            "--announce-served-name",
            "--offline",
            "--idle-release",
            f"{int(idle)}s" if idle > 0 else "off",
            *pick.args,
        )
        env = {
            "HF_HOME": settings.resolved_hf_home(),
            **settings.backend(self.key).env,
            **pick.env,
        }
        if key:
            env["SPLASH_API_KEY"] = key
        return Launch(argv, env, signal.SIGINT)
