"""Stage colab/job_frontier_eval.sh for one build (fast | smart | q8) on the compute pool and print its launch line.

  python colab/frontier_eval_prep.py BUILD [--commit 34a6698] [--stage DIR] [--env K=V ...]
  compute run --need gpu[:h100] --cwd DIR --out "out/**" -- bash run.sh      (printed; DIR is outside the repo)

Every build gets latest's exact launch (tools/latest_engine.py: args, env, server config, the same expert profile);
the VM swaps only --model, so the three builds differ in their weights and nothing else.  Inputs, flat (the pool
sends files, run.sh copies them to /content): PolyStrata `git archive <commit> engine terminal`, latest_launch.json,
obl-iq4.eprof, the tokenizer folder as tokenizer.tar.gz, frontier_eval.py / latest_proof.py / latest_engine.py,
and for q8 the rebuild kit (tools/strip_ple_shard.py, tools/fetch_gguf_tensors.py, the PC yardstick's package.json
with the blk.40 tensor hashes, llama.cpp's gguf-py as gguf-py.tar.gz); for smart the PC's Hugging Face token
(hf_token: the build sits in the private repo).  Answers already recovered into
bench/logs/frontier_eval/<--run, default BUILD-commit>/ go along as prior_<bench>.jsonl, so a rerun resumes.
"""
import argparse
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import latest_engine  # noqa: E402
POLY = ROOT / "research/external/PolyStrata"
Q8_MANIFEST = ROOT / "models/qwen4-obliterated/Q8_0-Q8PLE/Qwen4-35B-A3B-OBLITERATED-Q8_0-Q8PLE-00001-of-00002.gguf.package.json"
GGUF_PY = ROOT / "src/llama.cpp-59b716523/gguf-py"


def tar_dir(src: Path, dst: Path, skip=("__pycache__", "tests", "examples")):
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build", choices=("fast", "smart", "q8"))
    ap.add_argument("--commit", default="34a6698")
    ap.add_argument("--candidate", action="store_true", help="stage --commit although latest runs another engine (a soak of a fix, never exam answers for latest)")
    ap.add_argument("--launch", default=None, help="a frozen latest_launch.json (colab/frontier_eval_launch.json: the 2026-12-09 exams' "
                    "34a6698 launch) instead of latest's live one, so a promotion mid-exam changes nothing")
    ap.add_argument("--stage", type=Path, default=None, help="default ~/.cache/qwen4-frontier-stage/<build>")
    ap.add_argument("--env", action="append", default=[], help="K=V for the job (BENCHES, LIMIT, PARALLEL, BATCH, ...)")
    ap.add_argument("--run", default=None, help="answers folder under bench/logs/frontier_eval (default <build>-<commit>)")
    a = ap.parse_args()
    stage = (a.stage or Path.home() / ".cache/qwen4-frontier-stage" / a.build).resolve()
    inputs = stage.parent / f"{stage.name}-inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for old in inputs.iterdir():
        old.unlink()
    git = ["git", "-C", str(POLY), "-c", "core.autocrlf=false"]
    sha = subprocess.run(git + ["rev-parse", "--short", a.commit], check=True, capture_output=True, text=True).stdout.strip()
    (inputs / "poly_src.tar.gz").write_bytes(subprocess.run(git + ["archive", "--format=tar.gz", sha, "engine", "terminal"],
                                                            check=True, capture_output=True).stdout)
    (inputs / "poly_commit.txt").write_text(sha, newline="\n")
    (inputs / "obl-iq4.eprof").write_bytes((ROOT / "tools/qwen4-gateway/obl-iq4.eprof").read_bytes().replace(b"\r\n", b"\n"))
    if a.launch:   # the exam's frozen launch: every shard of every build runs the same args, env and engine
        (inputs / latest_engine.LAUNCH_FILE).write_bytes(Path(a.launch).read_bytes().replace(b"\r\n", b"\n"))
        rec = latest_engine.load_record(inputs / latest_engine.LAUNCH_FILE)
        if rec.get("engine_commit") and not sha.startswith(rec["engine_commit"][:7]):
            raise SystemExit(f"{a.launch} was frozen on engine {rec['engine_commit']}, staging {sha}: pass --commit {rec['engine_commit']}")
    else:
        rec = latest_engine.load_record(latest_engine.stage(inputs))
    if not a.launch and rec.get("engine_commit") and not sha.startswith(rec["engine_commit"][:7]) and not a.candidate:
        raise SystemExit(f"latest's checkpoint says engine {rec['engine_commit']}, staging {sha}: pass --commit to match")
    tar_dir(ROOT / "tools/qwen4-gateway/poly-tokenizer/tokenizer", inputs / "tokenizer.tar.gz")
    files = [ROOT / "bench/frontier_eval.py", ROOT / "colab/latest_proof.py", ROOT / "tools/latest_engine.py"]
    if a.build == "q8":
        files += [ROOT / "tools/strip_ple_shard.py", ROOT / "tools/fetch_gguf_tensors.py"]
        (inputs / "q8_shard1.package.json").write_bytes(Q8_MANIFEST.read_bytes())
        tar_dir(GGUF_PY, inputs / "gguf-py.tar.gz")
    if a.build == "smart":
        from huggingface_hub import get_token
        tok = get_token()
        if not tok:
            raise SystemExit("smart needs a Hugging Face login on this PC (`hf auth login`): the build is in the private repo")
        (inputs / "hf_token").write_text(tok, newline="\n")
    prior = ROOT / "bench/logs/frontier_eval" / (a.run or f"{a.build}-{sha}")
    for f in sorted(prior.glob("*.jsonl")) if prior.exists() else []:
        (inputs / f"prior_{f.name}").write_bytes(f.read_bytes())
        print(f"resume: {f.name} ({sum(1 for _ in f.open(encoding='utf-8'))} rows)")
    env = [f"BUILD={a.build}"] + a.env
    subprocess.run([sys.executable, str(ROOT / "colab/compute_stage.py"), str(stage), str(ROOT / "colab/job_frontier_eval.sh"),
                    *map(str, files), str(inputs), *[x for e in env for x in ("--env", e)]], check=True)
    print(f"answers recover into {prior} with:\n  python bench/frontier_eval.py recover <job log> --out {prior.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
