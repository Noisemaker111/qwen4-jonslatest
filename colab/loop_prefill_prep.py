"""Stage colab/job_loop_prefill_verdict.sh for the compute pool (`compute run --need gpu:l4 --no-paid`).

Extracts the 64 KB 32x512 token IDs from bench/logs/q8_base_local.kld, the 8 weakest daily-work tasks
(0,1,6,10,14,19,22,23) from bench/daily/data/tasks.jsonl, PolyStrata 34a6698 engine+terminal, latest_launch.json,
and models/looped-qwen4/loop_t2_prefolded.bin into a staging directory outside the repo.
"""
from __future__ import annotations

import argparse
import io
import json
import struct
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import latest_engine  # noqa: E402

POLY = ROOT / "research/external/PolyStrata"
WEAK_IDS = {0, 1, 6, 10, 14, 19, 22, 23}


def tar_dir(src: Path, dst: Path, skip=("__pycache__", "tests", "examples")) -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for p in sorted(src.rglob("*")):
            if p.is_file() and not any(s in p.relative_to(src).parts for s in skip):
                data = p.read_bytes()
                if p.suffix in (".py", ".toml", ".jinja", ".json", ".txt"):
                    data = data.replace(b"\r\n", b"\n")
                info = tarfile.TarInfo(p.relative_to(src).as_posix())
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    dst.write_bytes(buf.getvalue())


def extract_kld_tokens(kld_path: Path, dst: Path) -> None:
    with kld_path.open("rb") as f:
        if f.read(8) != b"_logits_":
            raise SystemExit(f"{kld_path}: bad KLD base header")
        n_ctx, _n_vocab, n_chunk = struct.unpack("<3i", f.read(12))
        tok_bytes = f.read(4 * n_ctx * n_chunk)
        if len(tok_bytes) != 4 * n_ctx * n_chunk:
            raise SystemExit(f"{kld_path}: short read on tokens")
    dst.write_bytes(tok_bytes)
    print(f"extracted {n_chunk}x{n_ctx} tokens ({len(tok_bytes)} bytes) -> {dst.name}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--commit", default="34a6698")
    ap.add_argument("--stage", type=Path, default=Path.home() / ".cache/qwen4-loop-verdict-stage")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args()

    stage = a.stage.resolve()
    inputs = stage.parent / f"{stage.name}-inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for old in inputs.iterdir():
        old.unlink()

    git = ["git", "-C", str(POLY), "-c", "core.autocrlf=false"]
    sha = subprocess.run(git + ["rev-parse", "--short", a.commit], check=True, capture_output=True, text=True).stdout.strip()
    (inputs / "poly_src.tar.gz").write_bytes(
        subprocess.run(git + ["archive", "--format=tar.gz", sha, "engine", "terminal"], check=True, capture_output=True).stdout
    )
    (inputs / "poly_commit.txt").write_text(sha, newline="\n")
    (inputs / "obl-iq4.eprof").write_bytes((ROOT / "tools/qwen4-gateway/obl-iq4.eprof").read_bytes().replace(b"\r\n", b"\n"))
    latest_engine.stage(inputs)
    tar_dir(ROOT / "tools/qwen4-gateway/poly-tokenizer/tokenizer", inputs / "tokenizer.tar.gz")
    extract_kld_tokens(ROOT / "bench/logs/q8_base_local.kld", inputs / "kld_tokens_32x512.bin")

    # Filter the 8 weakest daily-work tasks transiently into inputs (never committed)
    tasks_src = ROOT / "bench/daily/data/tasks.jsonl"
    weak_lines = [l for l in tasks_src.read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l)["id"] in WEAK_IDS]
    assert len(weak_lines) == 8, f"expected 8 weak tasks, got {len(weak_lines)}"
    (inputs / "daily_tasks_8.jsonl").write_text("\n".join(weak_lines) + "\n", encoding="utf-8", newline="\n")

    files = [
        ROOT / "colab/loop_prefill_eval.py",
        ROOT / "tools/latest_engine.py",
        ROOT / "bench/eval_suite.py",
        ROOT / "bench/datasets.json",
        ROOT / "bench/logs/obl-iq4-prefill-request.json",
        ROOT / "models/looped-qwen4/loop_t2_prefolded.bin",
    ]
    subprocess.run(
        [
            sys.executable, str(ROOT / "colab/compute_stage.py"), str(stage),
            str(ROOT / "colab/job_loop_prefill_verdict.sh"),
            *map(str, files), str(inputs),
            *[x for e in a.env for x in ("--env", e)],
        ],
        check=True,
    )
    print(f"Launch:\n  compute run --need gpu:l4 --no-paid --cwd {stage} --out \"out/**\" -- bash run.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
