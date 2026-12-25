"""oMLX: models in folders; chat and embeddings in one process.

melo_serve gives each oMLX instance a base path of its own and a model folder
holding one link, named after the served name, to the pick's model. Settings go
in ``OMLX_*`` variables, since ``serve --port`` and the like are written back into
oMLX's ``settings.json``.
"""

from __future__ import annotations

import json
import shutil
import signal
from pathlib import Path

from melo_serve.adapters.base import (
    Adapter,
    InstallPlan,
    Launch,
    Problem,
    hf_snapshot,
    listed_length,
)
from melo_serve.catalog import HubRepo, Pick
from melo_serve.settings import Settings

APP_CLI = "/Applications/oMLX.app/Contents/MacOS/omlx-cli"
USER_APP_CLI = "~/Applications/oMLX.app/Contents/MacOS/omlx-cli"  # where get puts it
VERSION = "0.8.9"
RELEASES = "https://github.com/jundot/omlx/releases"
DMG_BASE = f"{RELEASES}/download/v{VERSION}/"
DMGS = (  # (first macOS major it is for, file, bytes, sha256); one DMG per macOS line
    (
        15,
        f"oMLX-{VERSION}-macos15-sequoia.dmg",
        393522131,
        "9ba54443d82b6180d3396eb689c098b026a9b15b1eb599d884a0698dd8b8f412",
    ),
    (
        26,
        f"oMLX-{VERSION}-macos26-27.dmg",
        405651272,
        "a8d48a76ebf0253cea0bbca61ebe8d3c39af0c19877b63ffca7676080a6264f9",
    ),
)


def missing_weights(path: Path) -> Problem | None:
    """Why the model folder at *path* cannot load yet; None when its weights are there.

    A download cut short leaves the small files and the shard index, but not
    every shard; a cache link to a missing blob counts as missing.
    """
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        found = any(p.is_file() for p in path.glob("*.safetensors"))
        return None if found else Problem("no_weights", "it has no weight files")
    try:
        shards = set(
            json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return Problem("index_unreadable", f"{index.name} cannot be read")
    missing = [shard for shard in shards if not (path / shard).is_file()]
    if not missing:
        return None
    return Problem(
        "partial",
        f"{len(missing)} of {len(shards)} weight files are missing",
        {"missing": len(missing), "total": len(shards)},
    )


class OmlxAdapter(Adapter):
    key = "omlx"
    name = "oMLX"
    releases_url = RELEASES
    default_command = ("omlx",)
    install_hint = "melo-serve get <pick> installs it"
    tested_versions = ("0.8.",)
    known_paths = (APP_CLI, USER_APP_CLI)

    def install_plan(self, macos: tuple[int, ...]) -> InstallPlan | None:
        """The pinned DMG for this macOS: 15, or 26 and later; none for older."""
        fits = [dmg for dmg in DMGS if dmg[0] <= macos[0]]
        if not fits:
            return None
        _, file, size, sha256 = fits[-1]
        return InstallPlan(
            "dmg", VERSION, size, "~/Applications/oMLX.app",
            url=DMG_BASE + file, file=file, sha256=sha256,
        )  # fmt: skip

    def release_path(self, pick: Pick) -> str:
        return f"/v1/models/{pick.served_name}/unload"

    def context_path(self) -> str:
        return "/v1/models/status"

    def context_length(self, reply: object, pick: Pick) -> int | None:
        """``max_context_window`` of the entry named *pick*'s served name in oMLX's
        ``{"models": [...]}``: the limit it runs the model with (lowered once loaded)."""
        return listed_length(reply, "models", pick.served_name, "max_context_window")

    def hub_files(self, pick: Pick) -> tuple[HubRepo, ...]:
        """The whole repo: oMLX loads the folder as it is."""
        return () if pick.is_local else (HubRepo(pick.source),)

    def model_path(self, pick: Pick, settings: Settings) -> Path | None:
        if pick.is_local:
            path = Path(pick.source).expanduser()
            return path if path.is_dir() else None
        return hf_snapshot(pick.source, settings.resolved_hf_home())

    def diagnose(self, pick: Pick, settings: Settings) -> Problem | None:
        path = self.model_path(pick, settings)
        if path is None:
            if pick.is_local:
                return Problem(
                    "folder_missing", f"the folder {pick.source} does not exist"
                )
            return Problem(
                "not_downloaded", "not downloaded yet (not in the Hugging Face cache)"
            )
        if not (path / "config.json").is_file():
            return Problem("no_config", f"{path} has no config.json")
        problem = missing_weights(path)
        if problem is None:
            return None
        return Problem(
            problem.code, f"only partly downloaded: {problem.text}", problem.args
        )

    def model_files(self, pick: Pick, settings: Settings) -> list[Path]:
        path = self.model_path(pick, settings)
        if path is None or self.diagnose(pick, settings):
            return []
        return [p.resolve() for p in path.rglob("*") if p.is_file()]

    def launch(
        self, pick: Pick, *, port: int, key: str, workdir: Path, settings: Settings
    ) -> Launch:
        model = self.model_path(pick, settings)
        if model is None:
            raise FileNotFoundError(self.installed(pick, settings))
        models = workdir / "models"
        if models.is_dir() and not models.is_symlink():
            shutil.rmtree(models)  # holds links only, and rmtree never follows them
        elif models.exists() or models.is_symlink():
            models.unlink()
        models.mkdir(parents=True)
        (models / pick.served_name).symlink_to(model.resolve())
        env = {
            "OMLX_BASE_PATH": str(workdir),
            "OMLX_MODEL_DIR": str(models),
            "OMLX_HOST": "127.0.0.1",
            "OMLX_PORT": str(port),
            "OMLX_HEADLESS": "1",
            "OMLX_HF_CACHE_ENABLED": "0",
            "HF_HOME": settings.resolved_hf_home(),
            **settings.backend(self.key).env,
            **pick.env,
        }
        if key:
            env["OMLX_API_KEY"] = key
        return Launch(
            (*self.command(settings), "serve", *pick.args), env, signal.SIGINT
        )
