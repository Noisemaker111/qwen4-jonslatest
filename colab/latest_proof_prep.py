"""Stage the inputs of colab/job_latest_proof.sh in bench/logs/latest_proof/ (no GPU, no model) and print the launch.

  python colab/latest_proof_prep.py [--commit jonslatest] [--out DIR] [--without FLAG|PREFIX*] [--extra-arg A] [--env K=V]

--without / --extra-arg / --env reshape the staged latest_launch.json (a candidate run under latest's own proof), e.g.
Native QSA: --without="--basinkv*" --extra-arg=--kv --extra-arg=q8_0 --extra-arg=--kv-vram-rows --extra-arg=32768
--env STRATA_QSA_TC=1 --out bench/logs/qsa_512k_proof_stage.

- poly_src.tar.gz: `git -c core.autocrlf=false archive <commit> engine terminal` of PolyStrata (LF; the engine builds
  from it and terminal/serve/server.py serves the evals), poly_commit.txt its short sha.
- obl-iq4.eprof (LF), latest_launch.json (tools/latest_engine.py: the gateway's exact args, env and config) and
  latest_engine.py, which the VM script shapes them with.
- the context fixtures (bench/logs/obl-iq4-{256k,512k}[-multihop]-request.json; make missing ones with
  bench/ctx256k.py --write-fixture [--multihop]) and the tokenizer folder the server reads.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import latest_engine  # noqa: E402
POLY = ROOT / "research/external/PolyStrata"
OUT = ROOT / "bench/logs/latest_proof"
FIXTURES = ["obl-iq4-16k-request.json", "obl-iq4-256k-request.json", "obl-iq4-512k-request.json", "obl-iq4-256k-multihop-request.json",
            "obl-iq4-512k-multihop-request.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", default="jonslatest")
    ap.add_argument("--out", type=Path, default=OUT, help="staging folder (default bench/logs/latest_proof)")
    ap.add_argument("--without", action="append", default=[], help="drop one of latest's flags; PREFIX* drops all")
    ap.add_argument("--extra-arg", action="append", default=[], help="engine arg replacing/adding to latest's (repeat)")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE added to latest's engine env (repeat)")
    a = ap.parse_args()
    out = a.out if a.out.is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", str(POLY), "-c", "core.autocrlf=false"]
    sha = subprocess.run(git + ["rev-parse", "--short", a.commit], check=True, capture_output=True, text=True).stdout.strip()
    (out / "poly_src.tar.gz").write_bytes(subprocess.run(git + ["archive", "--format=tar.gz", sha, "engine", "terminal"],
                                                         check=True, capture_output=True).stdout)
    (out / "poly_commit.txt").write_text(sha, newline="\n")
    eprof = ROOT / "tools/qwen4-gateway/obl-iq4.eprof"
    (out / "obl-iq4.eprof").write_bytes(eprof.read_bytes().replace(b"\r\n", b"\n"))
    launch = latest_engine.stage(out)
    if a.without or a.extra_arg or a.env:
        rec = latest_engine.load_record(launch)
        drop = [f for f in a.without if not f.endswith("*")]
        drop += sorted({x for f in a.without if f.endswith("*") for x in rec["args"] if x.startswith(f[:-1])})
        rec["args"] = latest_engine.shape(rec["args"], without=tuple(drop), extra=a.extra_arg)
        rec["env"].update(kv.split("=", 1) for kv in a.env)
        rec["overrides"] = {"without": drop, "extra": a.extra_arg, "env": a.env}
        launch.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("launch override:", json.dumps(rec["overrides"]))
    files = [out / n for n in ("poly_src.tar.gz", "poly_commit.txt", "obl-iq4.eprof", latest_engine.LAUNCH_FILE)]
    files += [ROOT / "bench/logs" / f for f in FIXTURES]
    missing = [f for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"missing: {missing}")
    files += [ROOT / "tools/qwen4-gateway/poly-tokenizer/tokenizer", ROOT / "colab/latest_proof.py", ROOT / "tools/latest_engine.py",
              ROOT / "bench/frontier_eval.py"]
    print(f"PolyStrata {a.commit} = {sha}, staged in {out}")
    print("python colab/job.py pack-run <session> colab/job_latest_proof.sh " +
          " ".join(f.relative_to(ROOT).as_posix() for f in files) + " --env PHASE=smoke|ctx|eval|all")


if __name__ == "__main__":
    main()
