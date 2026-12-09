"""Automated doc-sync drift check for README.md, AGENTS.md, STATE.md, and docs/POLYSTRATA_MAP.md.

Catches stale documentation before another agent wastes turns on outdated paths,
flags, or tool behavior. Wired into `tools/test_tooling.py` so doc drift fails
the repo check with an exact message naming which doc to update.

Run directly:
  python tools/check_docs_sync.py
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC_FILES = (
    ROOT / "README.md",
    ROOT / "AGENTS.md",
    ROOT / "STATE.md",
    ROOT / "docs" / "POLYSTRATA_MAP.md",
)
LATEST_CFG = ROOT / "tools" / "qwen4-gateway" / "polystrata-obliterated-iq4.json"
ENGINE_BRANCH = "jonslatest"
README_LATEST_HEADING = "## What latest is right now"
# Docs that say what Jon runs and what the goal is: retired names, goals and engines must not come back.
ONE_NAME_DOCS = ("AGENTS.md", "STATE.md", "README.md", "CREDITS.md", "docs/POLYSTRATA_MAP.md",
                 "docs/MULTICHAT_THROUGHPUT.md", "docs/PERF_FIRST_REASONING.md")
RETIRED_NAME_RE = re.compile(r"flagship", re.I)
# (pattern, what it was, what to say instead) — each retired by Jon; dated history lives in docs/LOG.md and archive/.
RETIRED_TERMS = (
    (RETIRED_NAME_RE, 'says "flagship"',
     f"what Jon runs is called latest (`qwen4-jonslatest`), a build is a checkpoint (`qwen4-NN-what-it-tried`), "
     f"the engine branch is `{ENGINE_BRANCH}`"),
    (re.compile(r"97\s*%\s*\+?\s*(same|goal|target|top-p)|(goal|target)\D{0,20}97\s*%", re.I), "states the retired 97% goal",
     "the quality bar is KLD vs BF16 no worse than Q8_0's on the same backend (`<= ~0.025`) plus real frontier evals (AGENTS.md)"),
    (re.compile(r"game-mode|game_mode", re.I), 'mentions "game-mode"',
     "game-mode was removed 2026-12-06; the gateway (engine_guard) and `compute run --need rtx3070` yield to a game on their own"),
    (re.compile(r"qwen4-best|qwen4-08\b"), "names a retired model id",
     "the one model is `qwen4-jonslatest` on PolyStrata; no llama.cpp fallback (`qwen4-08`), no `qwen4-best`"),
)
POLY_ROOT = ROOT / "research" / "external" / "PolyStrata"

# Matches repo-relative paths inside backticks like `tools/build_poly.py` or `engine/src/poly/engine.cpp`.
_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_REPO_PREFIXES = (
    "tools/",
    "bench/",
    "docs/",
    "colab/",
    "research/",
    "dashboard/",
    "models/",
    "src/",
)
_POLY_PREFIXES = ("engine/", "terminal/")


def _extract_candidate_paths(markdown_text: str) -> list[str]:
    found: list[str] = []
    for raw in _BACKTICK_RE.findall(markdown_text):
        # Inspect whitespace-delimited tokens so commands like `python tools/build_poly.py <dir>` are checked too.
        for tok in raw.split():
            cleaned = tok.strip(",;:()[]'\"")
            if not cleaned or any(ch in cleaned for ch in ("*", "<", ">", "{", "}", "$", "http://", "https://")):
                continue
            if cleaned.startswith(_REPO_PREFIXES) or cleaned.startswith(_POLY_PREFIXES):
                found.append(cleaned)
    return sorted(set(found))


def check_doc_paths(doc_path: Path, root: Path = ROOT, poly_root: Path = POLY_ROOT) -> list[str]:
    """Return error messages for any backticked repo/PolyStrata path in `doc_path` that does not exist."""
    errors: list[str] = []
    text = doc_path.read_text(encoding="utf-8")
    rel_doc = doc_path.relative_to(root).as_posix() if doc_path.is_relative_to(root) else str(doc_path)
    missing = []
    for rel in _extract_candidate_paths(text):
        target = poly_root / rel if rel.startswith(_POLY_PREFIXES) else root / rel
        if not target.exists():
            missing.append(rel)
    ignored = _git_ignored(root, [rel for rel in missing if not rel.startswith(_POLY_PREFIXES)])
    for rel in missing:
        # A gitignored path is a runtime file (a pause flag, a lock, a downloaded model), present only sometimes.
        if rel not in ignored:
            errors.append(
                f"{rel_doc}: references missing path `{rel}` — update {rel_doc} to match the current file layout"
            )
    return errors


def _git_ignored(root: Path, rels: list[str]) -> set[str]:
    if not rels:
        return set()
    out = subprocess.run(["git", "check-ignore", "--", *rels], cwd=root, capture_output=True, text=True)
    return {line.strip() for line in out.stdout.splitlines() if line.strip()}


def _flag_value(args: list[str], flag: str) -> str | None:
    for i, item in enumerate(args):
        if item == flag and i + 1 < len(args):
            return str(args[i + 1])
    return None


def check_latest_config_sync(
    state_text: str,
    map_text: str,
    cfg: dict,
) -> list[str]:
    """Verify key latest config flags match what STATE.md and docs/POLYSTRATA_MAP.md document."""
    errors: list[str] = []
    args = [str(a) for a in cfg.get("args", [])]
    for flag in ("--batch", "--conversation-cache-mib", "--conversation-cache-slots", "--ram-experts-mib", "--prompt-batch"):
        val = _flag_value(args, flag)
        if val is None:
            continue
        expected_pair = f"{flag} {val}"
        if expected_pair not in state_text:
            errors.append(
                f"STATE.md: latest config has `{expected_pair}` in polystrata-obliterated-iq4.json, "
                f"but STATE.md does not list `{expected_pair}` — update STATE.md"
            )
    vram_res = _flag_value(args, "--vram-reserve-mib")
    if vram_res is not None and f"--vram-reserve-mib {vram_res}" not in map_text:
        errors.append(
            f"docs/POLYSTRATA_MAP.md: latest config has `--vram-reserve-mib {vram_res}` — update docs/POLYSTRATA_MAP.md"
        )
    ram_exp = _flag_value(args, "--ram-experts-mib")
    if ram_exp is not None and f"--ram-experts-mib {ram_exp}" not in map_text:
        errors.append(
            f"docs/POLYSTRATA_MAP.md: latest config has `--ram-experts-mib {ram_exp}` — update docs/POLYSTRATA_MAP.md"
        )
    return errors


def check_one_name(docs: dict[str, str]) -> list[str]:
    """Fail when a doc calls what Jon runs anything but latest (`qwen4-jonslatest`)."""
    errors: list[str] = []
    for name, text in docs.items():
        for n, line in enumerate(text.splitlines(), 1):
            for pattern, what, instead in RETIRED_TERMS:
                if pattern.search(line):
                    errors.append(f"{name}:{n}: {what} — {instead}; reword {name}:{n}")
    return errors


def _readme_latest_section(readme_text: str) -> str | None:
    start = readme_text.find(README_LATEST_HEADING)
    if start < 0:
        return None
    rest = readme_text[start + len(README_LATEST_HEADING):]
    nxt = re.search(r"^## ", rest, re.M)
    return rest[: nxt.start()] if nxt else rest


def _bullet_ticks(section: str, label: str) -> list[str]:
    m = re.search(rf"^- {re.escape(label)}:(.*)$", section, re.M)
    return _BACKTICK_RE.findall(m.group(1)) if m else []


def engine_branch_head(poly_root: Path = POLY_ROOT) -> str | None:
    """Full hash of the engine's `jonslatest` branch, '' if the branch is missing, None if there is no engine clone."""
    if not (poly_root / ".git").exists():
        return None
    out = subprocess.run(
        ["git", "-C", str(poly_root), "rev-parse", "--verify", "--quiet", f"refs/heads/{ENGINE_BRANCH}"],
        capture_output=True, text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def check_readme_latest(readme_text: str, checkpoints_cfg: dict, engine_head: str | None) -> list[str]:
    """README.md's "What latest is right now" must name the checkpoint marked latest, its model, engine and commit."""
    cp_file = "tools/qwen4-gateway/checkpoints.json"
    marked = [c for c in checkpoints_cfg.get("checkpoints", []) if c.get("latest")]
    if len(marked) != 1:
        ids = ", ".join(c.get("id", "?") for c in marked) or "none"
        return [f"{cp_file}: exactly one checkpoint must have \"latest\": true (found: {ids}) — mark the one qwen4-jonslatest serves"]
    cp = marked[0]
    section = _readme_latest_section(readme_text)
    if section is None:
        return [f"README.md: missing the `{README_LATEST_HEADING}` section — add it back with Checkpoint, Model file, Engine and Settings lines"]
    errors: list[str] = []
    fix = f"update README.md's \"What latest is right now\" to match {cp_file} (or move \"latest\": true)"
    expect = {
        "Checkpoint": ("checkpoint id", cp.get("id")),
        "Model file": ("model path", cp.get("model")),
        "Engine": ("engine binary", cp.get("binary")),
        "Settings": ("engine config", cp.get("config")),
    }
    for label, (what, want) in expect.items():
        if want is None:
            continue
        ticks = _bullet_ticks(section, label)
        if not ticks or ticks[0] != want:
            got = f"`{ticks[0]}`" if ticks else "nothing"
            errors.append(f"README.md: \"- {label}:\" says {got} but latest's {what} is `{want}` — {fix}")
    commit = cp.get("engine_commit")
    if not commit:
        errors.append(f"{cp_file}: checkpoint `{cp.get('id')}` is latest but has no \"engine_commit\" — set it to the engine commit it was proven on")
        return errors
    engine_ticks = _bullet_ticks(section, "Engine")
    if ENGINE_BRANCH not in engine_ticks or commit not in engine_ticks:
        errors.append(
            f"README.md: \"- Engine:\" must say branch `{ENGINE_BRANCH}` at commit `{commit}` (latest's engine_commit) — {fix}"
        )
    if engine_head == "":
        errors.append(
            f"research/external/PolyStrata: branch `{ENGINE_BRANCH}` is missing — the engine branch latest runs is "
            f"`{ENGINE_BRANCH}`; recreate it at `{commit}`"
        )
    elif engine_head is not None and not engine_head.startswith(commit):
        errors.append(
            f"{cp_file}: latest's engine_commit is `{commit}` but engine branch `{ENGINE_BRANCH}` is at `{engine_head[:7]}` — "
            f"after its proof, set engine_commit and README.md's \"- Engine:\" commit to `{engine_head[:7]}` "
            f"(or move `{ENGINE_BRANCH}` back to `{commit}`)"
        )
    return errors


def check_dashboard_facts(facts: dict, cfg: dict) -> list[str]:
    """research/dashboard_facts.json feeds the live dashboard: its goal and engine text follow AGENTS.md and latest's config."""
    errors: list[str] = []
    name = "research/dashboard_facts.json"
    texts = {"goals.quality": str((facts.get("goals") or {}).get("quality", "")),
             "latest.engine": str((facts.get("latest") or {}).get("engine", ""))}
    for key, text in texts.items():
        for pattern, what, instead in RETIRED_TERMS:
            if pattern.search(text):
                errors.append(f"{name} {key}: {what} — {instead}")
    engine = texts["latest.engine"]
    for field in ("basinkv_index", "basinkv_kv_quant"):
        val = cfg.get(field)
        if cfg.get("basinkv") and val and str(val) not in engine:
            errors.append(f"{name} latest.engine: latest config has {field}={val} — say so in {name}")
    return errors


def run_all_checks(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    for doc in (root / "README.md", root / "AGENTS.md", root / "STATE.md", root / "docs" / "POLYSTRATA_MAP.md"):
        if not doc.exists():
            errors.append(f"Missing required doc: {doc}")
            continue
        errors.extend(check_doc_paths(doc, root=root, poly_root=root / "research" / "external" / "PolyStrata"))

    cfg_path = root / "tools" / "qwen4-gateway" / "polystrata-obliterated-iq4.json"
    state_path = root / "STATE.md"
    map_path = root / "docs" / "POLYSTRATA_MAP.md"
    if cfg_path.exists() and state_path.exists() and map_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        errors.extend(
            check_latest_config_sync(
                state_path.read_text(encoding="utf-8"),
                map_path.read_text(encoding="utf-8"),
                cfg,
            )
        )
    errors.extend(check_one_name({n: (root / n).read_text(encoding="utf-8") for n in ONE_NAME_DOCS if (root / n).exists()}))
    facts = root / "research" / "dashboard_facts.json"
    if facts.exists() and cfg_path.exists():
        errors.extend(check_dashboard_facts(json.loads(facts.read_text(encoding="utf-8")),
                                            json.loads(cfg_path.read_text(encoding="utf-8"))))
    readme, cps = root / "README.md", root / "tools" / "qwen4-gateway" / "checkpoints.json"
    if readme.exists() and cps.exists():
        errors.extend(
            check_readme_latest(
                readme.read_text(encoding="utf-8"),
                json.loads(cps.read_text(encoding="utf-8")),
                engine_branch_head(root / "research" / "external" / "PolyStrata"),
            )
        )
    return errors


def main() -> int:
    errors = run_all_checks()
    if errors:
        print("DOC SYNC CHECK FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("DOC SYNC OK: README.md, AGENTS.md, STATE.md, and docs/POLYSTRATA_MAP.md match live paths, latest's checkpoint and config.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
