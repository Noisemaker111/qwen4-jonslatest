"""Latest's strata-poly launch (args + env) from one source: what the gateway really runs, for every bench/Colab launcher.

The live checkpoint is the one marked "latest": true in tools/qwen4-gateway/checkpoints.json.  Its engine arguments
come from PolyStrata's own `serve.server.engine_args(cfg, exe, announce=False)` (the call the gateway's server.py child
makes), so BasinKV, --conversation-cache-min-tokens and anything the server derives from the config are included; its
environment is the checkpoint's "env".  Launchers start from `command()` / `env()` and put only their deliberate
overrides on top (a pinned placement, a solo arg set, another model).  Colab VM scripts cannot import this: their
PC-side prep scripts call `stage(out_dir)`, which writes `latest_launch.json`; the VM script gets this file too (stdlib
only until args() is called) and shapes the staged args with `load_record()` + `shape()`.

  python tools/latest_engine.py          # the command and env the gateway starts latest with
  python tools/latest_engine.py --json   # the same as the latest_launch.json record
  python tools/latest_engine.py --stage DIR   # write DIR/latest_launch.json for a Colab job

No launcher may spell out latest's BasinKV flags or STRATA_* env itself (tools/test_tooling.py LatestEngineSingleSourceTest).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / "tools/qwen4-gateway/checkpoints.json"
LAUNCH_FILE = "latest_launch.json"
# A run of one request: no slots, no parked conversations (the decode/prefill probes' "solo" arg set).
SOLO_DROP = ("--batch", "--conversation-cache-mib", "--conversation-cache-slots", "--conversation-cache-min-tokens")


@lru_cache(maxsize=1)
def checkpoint() -> dict:
    data = json.loads(CHECKPOINTS.read_text(encoding="utf-8"))
    latest = [c for c in data["checkpoints"] if c.get("latest")]
    if len(latest) != 1:
        raise RuntimeError(f"{CHECKPOINTS}: expected exactly one checkpoint with \"latest\": true, found {len(latest)}")
    return latest[0]


@lru_cache(maxsize=1)
def config() -> dict:
    return json.loads((ROOT / checkpoint()["config"]).read_text(encoding="utf-8"))


def _home() -> Path:
    """The checkout that holds PolyStrata, models and the venv: this one, or the main one a worktree's config names."""
    if (ROOT / "research/external/PolyStrata/terminal").is_dir():
        return ROOT
    return Path(config().get("cwd") or ROOT)


def exe() -> Path:
    """Latest's engine binary (the checkpoint's "binary", as the gateway's config "exe" names it)."""
    local = ROOT / checkpoint()["binary"]
    return local if local.exists() else Path(config()["exe"])


@lru_cache(maxsize=1)
def _server():
    home = _home()
    for p in (home / "tools/venv/Lib/site-packages", home / "research/external/PolyStrata/terminal"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from serve import server  # noqa: E402  (PolyStrata terminal; jinja2 comes from the venv)
    return server


@lru_cache(maxsize=1)
def _args() -> tuple[str, ...]:
    cfg = config()
    return tuple(_server().engine_args(cfg, cfg["exe"], announce=False))


def args() -> list[str]:
    """The engine arguments the gateway starts latest with (without the program)."""
    return list(_args())


def env() -> dict[str, str]:
    """The environment latest's engine gets on top of the inherited one (the checkpoint's "env")."""
    return {k: str(v) for k, v in checkpoint().get("env", {}).items()}


def basinkv_flags(resident: int | None = None, a: list[str] | None = None) -> list[str]:
    """Latest's BasinKV flags (from `a` or `args()`), with an optional resident-window override for KV A/Bs."""
    a = args() if a is None else list(a)
    out: list[str] = []
    i = 0
    while i < len(a):
        if a[i].startswith("--basinkv"):
            out.append(a[i])
            if _takes_value(a, i):
                out.append(a[i + 1])
                i += 2
                continue
        i += 1
    if resident is not None:
        out = set_flag(out, "--basinkv-resident", resident)
    return out


def _takes_value(a: list[str], i: int) -> bool:
    return i + 1 < len(a) and not a[i + 1].startswith("--")


def drop(a: list[str], *flags: str) -> list[str]:
    """`a` without the given flags (and their values); a flag ending in `*` drops every flag with that prefix
    (`--basinkv*` = BasinKV off, so a script never spells out latest's BasinKV flags)."""
    exact = {f for f in flags if not f.endswith("*")}
    prefixes = tuple(f[:-1] for f in flags if f.endswith("*"))
    out, i = [], 0
    while i < len(a):
        if a[i] in exact or (prefixes and a[i].startswith(prefixes)):
            i += 2 if _takes_value(a, i) else 1
            continue
        out.append(a[i])
        i += 1
    return out


def set_flag(a: list[str], flag: str, value=None) -> list[str]:
    """`a` with `flag` set to `value` in place (appended when absent); value None = a switch with no value."""
    out = list(a)
    if flag in out:
        i = out.index(flag)
        if value is None:
            if _takes_value(out, i):
                del out[i + 1]
        elif _takes_value(out, i):
            out[i + 1] = str(value)
        else:
            out.insert(i + 1, str(value))
        return out
    return out + [flag] + ([] if value is None else [str(value)])


def override(a: list[str], extra: list[str]) -> list[str]:
    """`a` with every flag of `extra` replacing latest's value of that flag (others appended in order)."""
    out, i = list(a), 0
    while i < len(extra):
        flag = extra[i]
        if _takes_value(extra, i):
            out = set_flag(out, flag, extra[i + 1])
            i += 2
        else:
            out = set_flag(out, flag)
            i += 1
    return out


def flag_value(a: list[str], flag: str) -> str | None:
    return a[a.index(flag) + 1] if flag in a and a.index(flag) + 1 < len(a) else None


def shape(a: list[str], *, model: str | Path | None = None, expert_profile: str | Path | None = None,
          solo: bool = False, without: tuple[str, ...] = (), extra: list[str] | None = None) -> list[str]:
    """Engine args `a` with --model / --expert-profile swapped, `without` flags dropped (solo: SOLO_DROP too) and
    `extra` flags replacing the value of the same flag (new ones appended)."""
    a = list(a)
    if model is not None:
        a = set_flag(a, "--model", model)
    if expert_profile is not None:
        a = set_flag(a, "--expert-profile", expert_profile)
    a = drop(a, *(tuple(without) + (SOLO_DROP if solo else ())))
    return override(a, list(extra)) if extra else a


def command(binary: str | Path | None = None, **kw) -> list[str]:
    """[binary] + latest's args, shaped by `shape()`'s keywords (model, expert_profile, solo, without, extra)."""
    return [str(binary if binary is not None else exe())] + shape(args(), **kw)


def load_record(path: str | Path) -> dict:
    """A staged latest_launch.json (on a Colab VM, which has no checkpoints.json): {"args", "env", "config", ...}."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def launch_record() -> dict:
    """Everything a machine without this checkout needs to start latest: args (PC paths), env, and the config."""
    c = checkpoint()
    return {"checkpoint": c["id"], "engine_commit": c.get("engine_commit"), "exe": str(exe()), "args": args(),
            "env": env(), "model": flag_value(args(), "--model"), "expert_profile": flag_value(args(), "--expert-profile"),
            "config": config()}


def stage(out_dir: str | Path) -> Path:
    """Write latest_launch.json into `out_dir` (a Colab prep's staging folder) and return its path."""
    p = Path(out_dir) / LAUNCH_FILE
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(launch_record(), indent=1) + "\n", encoding="utf-8", newline="\n")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print the latest_launch.json record")
    ap.add_argument("--stage", metavar="DIR", help="write DIR/latest_launch.json")
    a = ap.parse_args()
    if a.stage:
        print(stage(a.stage))
        return
    if a.json:
        print(json.dumps(launch_record(), indent=1))
        return
    print(" ".join(f"{k}={v}" for k, v in env().items()))
    print(shlex.join(command()))


if __name__ == "__main__":
    main()
