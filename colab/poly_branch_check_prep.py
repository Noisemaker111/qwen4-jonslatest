"""Stage the inputs of colab/job_poly_branch_check.sh in bench/logs/branch_check/ (one command, no GPU, no model).

  tools\\venv\\Scripts\\python.exe colab/poly_branch_check_prep.py [--tree NAME=REV ...]

- base.tar.gz: `git -c core.autocrlf=false archive <BASE> engine` (LF; this clone's autocrlf=true archive is CRLF and
  the LF diffs then miss every hunk on Linux), BASE = latest's branch `jonslatest`.  Trees travel as diffs.
- diffs.tar: diffs/<tree>.diff = `git diff --binary <BASE> <rev> -- engine` for every tree in TREES, and
  diffs/trees.txt (`name commit` lines, base first): the job builds exactly these trees.
- prompt_long.txt (tools/poly_bench.py's 14.8K prompt), prompt_short.txt, prompts_3chat.txt: token ids.
- obl-iq4.eprof (LF), latest_launch.json (tools/latest_engine.py: the gateway's exact args and env, which every VM
  script starts from), obl-iq4-prefill-request.json (decode_probe fixture).
Then: python colab/job.py pack-run <session> colab/job_poly_branch_check.sh <the files above> tools/latest_engine.py
colab/poly_branch_check.py [colab/poly_speed.py] --env PHASE=smoke|all|merged|speedbuild|speed --no-drive
(colab/job_poly_multichat.sh takes the same latest_launch.json + tools/latest_engine.py.)
"""
import argparse
import io
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLY = ROOT / "research/external/PolyStrata"
OUT = ROOT / "bench/logs/branch_check"
MODEL = ROOT / "models/qwen4-obliterated/UD-IQ4_XS-Q8PLE/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
BASE = "jonslatest"
# the wave of branches under test (2026-12-06): name -> rev; `merged` = every one of them merged on BASE
TREES = {"pfo": "feat/prefill-overhead", "pfs": "ce13b80", "solo": "feat/solo-decode-100",
         "bmtp": "feat/qwen4-batch-mtp", "merged": "opt/integrate-4"}
SYSTEM = "<|im_start|>system\nYou are a terse systems engineer. Answer directly with no filler.<|im_end|>\n"
QUESTIONS = [
    "Write a Python function that returns the n-th prime number, then explain its time complexity in two sentences.",
    "Explain how a hash map handles collisions, with a short C++ example using open addressing.",
    "Write a bash script that finds the ten largest files under a directory and prints their sizes in MiB.",
]


def git(*args):
    return subprocess.run(["git", "-C", str(POLY), "-c", "core.autocrlf=false", *args], check=True,
                          capture_output=True).stdout


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", action="append", default=[], help="NAME=REV: add or replace a tree")
    ap.add_argument("--only-trees", action="store_true", help="the --tree trees alone, not TREES' wave")
    ap.add_argument("--base", default=BASE, help="the tree every diff is against (default jonslatest)")
    ap.add_argument("--out", default=str(OUT), help="staging folder (one per track, so two tracks never mix inputs)")
    a = ap.parse_args()
    OUT = Path(a.out)
    base = a.base
    trees = {**({} if a.only_trees else TREES), **dict(t.split("=", 1) for t in a.tree)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "base.tar.gz").write_bytes(git("archive", "--format=tar.gz", base, "engine"))
    sha = lambda rev: git("rev-parse", "--short", rev).decode().strip()
    with tarfile.open(OUT / "diffs.tar", "w") as tf:
        listing = "".join(f"{n} {sha(r)}\n" for n, r in {"base": base, **trees}.items()).encode()
        info = tarfile.TarInfo("diffs/trees.txt")
        info.size = len(listing)
        tf.addfile(info, io.BytesIO(listing))
        for name, rev in trees.items():
            data = git("diff", "--binary", base, rev, "--", "engine")
            info = tarfile.TarInfo(f"diffs/{name}.diff")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
            print(f"{name}: {sha(rev)} diff {len(data)} bytes")
    sys.path.insert(0, str(ROOT / "tools"))
    sys.path.insert(0, str(POLY / "terminal/tools"))
    import poly_bench
    from strata_tokenizer import Tokenizer
    tok = Tokenizer.from_gguf(str(MODEL))
    chat = [tok.encode(f"{SYSTEM}<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<|thought|>\n")
            for q in QUESTIONS]
    (OUT / "prompt_long.txt").write_text(",".join(map(str, poly_bench.make_prompt_tokens(MODEL, 14800))))
    (OUT / "prompt_short.txt").write_text(",".join(map(str, chat[0])))
    (OUT / "prompts_3chat.txt").write_text("\n".join(",".join(map(str, c)) for c in chat))
    eprof = ROOT / "tools/qwen4-gateway/obl-iq4.eprof"
    (OUT / "obl-iq4.eprof").write_bytes(eprof.read_bytes().replace(b"\r\n", b"\n"))
    import latest_engine
    latest_engine.stage(OUT)
    (OUT / "prompt_check_batch.txt").write_text(",".join(map(str, poly_bench.make_prompt_tokens(MODEL, 600, variant=0))))
    shutil.copyfile(ROOT / "bench/logs/obl-iq4-prefill-request.json", OUT / "obl-iq4-prefill-request.json")
    print(f"staged in {OUT}")


if __name__ == "__main__":
    main()
