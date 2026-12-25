"""What an overview of memory and disk needs, as plain numbers (``GET /picks``).

Everything here only reads: ``stat`` and ``disk_usage``, no hashing, no walk of the
whole cache. Sizes count each real file once, so two picks that share a file (a
draft model, say) are not added twice.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from melo_serve import fit
from melo_serve.catalog import ROLES, Pick

GB = 10**9  # the catalog's disk_gb is decimal GB, as Hugging Face and macOS show sizes


def catalogue_bytes(pick: Pick) -> int | None:
    """The catalog's size of *pick* in plain bytes; None when it has none."""
    return None if pick.disk_gb is None else round(pick.disk_gb * GB)


def file_sizes(files: Iterable[Path]) -> dict[str, int]:
    """Bytes of each file by real path; a file that cannot be read is left out."""
    sizes: dict[str, int] = {}
    for path in files:
        real = os.path.realpath(path)
        try:
            sizes[real] = os.stat(real).st_size
        except OSError:
            continue
    return sizes


def memory_block(memory: fit.Memory | None) -> dict[str, Any] | None:
    if memory is None:
        return None
    return {
        "total_bytes": memory.total_bytes,
        "free_bytes": round(memory.total_bytes * memory.free_pct / 100),
        "free_pct": memory.free_pct,
    }


def served_block(
    current: Mapping[str, tuple[Pick, bool]], memory: fit.Memory | None
) -> dict[str, Any]:
    """Per role, the pick served now and its memory; None for a role without one."""
    block: dict[str, Any] = {}
    for role in ROLES:
        entry = current.get(role)
        if entry is None:
            block[role] = None
            continue
        pick, loaded = entry
        # Without the Mac's memory nothing counts as measured on it; the figure is the
        # catalog's mem_gb or an estimate from the size, and None when there is neither.
        gb, measured = fit.need_gb(pick, memory.total_gb if memory else 0.0)
        measured = measured and memory is not None
        block[role] = {
            "pick": pick.id,
            "mem_gb": gb,
            "measured": measured,
            "loaded": loaded,
        }
    return block


def disk_block(hf_home: str, models_bytes: int) -> dict[str, Any] | None:
    """Total and free bytes of the volume that holds the Hugging Face cache."""
    path = Path(hf_home) / "hub"
    try:
        usage = shutil.disk_usage(fit.existing_parent(path))
    except OSError:
        return None
    return {
        "path": str(path),
        "total_bytes": usage.total,
        "free_bytes": usage.free,
        "models_bytes": models_bytes,
    }
