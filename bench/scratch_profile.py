"""A per-run copy of an expert profile for bench launchers.

strata-poly writes its expert uses back into --expert-profile on exit.  A bench run handed the gateway's live
profile changes the placement live chats get, and gives every later run a different expert order, so A/Bs of one
binary disagree with themselves.  Every launcher passes scratch_eprof(path) instead of the path.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path


def scratch_eprof(eprof: str | Path | None, tag: str = "") -> Path | None:
    if eprof is None:
        return None
    copy = Path(tempfile.gettempdir()) / f"bench_{os.getpid()}{'_' + tag if tag else ''}.eprof"
    if Path(eprof).exists():
        shutil.copyfile(eprof, copy)
    else:  # no profile yet: the engine starts one, in the copy's place
        copy.unlink(missing_ok=True)
    return copy


def with_scratch_eprof(args: list[str]) -> list[str]:
    """An engine argument list with its --expert-profile pointed at a fresh copy."""
    out = list(args)
    for i, a in enumerate(out[:-1]):
        if a == "--expert-profile":
            out[i + 1] = str(scratch_eprof(out[i + 1]))
    return out
