"""Stage a colab/job_*.sh for the shared compute pool: `compute run --need gpu` instead of colab/job.py pack-run.

  python colab/compute_stage.py STAGE_DIR JOB_SCRIPT [FILE ...] [--env K=V ...]
  compute run --need gpu --cwd STAGE_DIR --out "out/**" -- bash run.sh

STAGE_DIR must sit outside this repo (the pool sends a non-git folder whole; inside the repo it would send the
repo minus ignored files, and staged inputs live under the ignored bench/logs/).  It gets the job script, the helpers
pack-run bundles (lib_job.sh, stage_util.py, milestone.py, prebuilt.py), each FILE (a file, or every file of a
folder such as colab/poly_branch_check_prep.py's --out) and run.sh, which copies them to /content, runs the job
with RUN_ID/JOB_NAME and the --env pairs set, and copies /content/pb's results into ./out for the pool to bring
back.  No Drive on such a VM: pinned models come from HF and builds compile (prebuilt/milestone calls miss).
"""
import argparse
import shlex
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HELPERS = ["lib_job.sh", "stage_util.py", "milestone.py", "prebuilt.py"]
# what run.sh brings back from /content/pb (small results, never models or builds)
RESULTS = "results.json check_batch.json ab.json logits.json unit.txt kbench.txt xid.txt logs arm_logs cb_logs ab_logs"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", type=Path)
    ap.add_argument("job", type=Path)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--env", action="append", default=[], help="K=V for the job")
    a = ap.parse_args()
    stage = a.stage.resolve()
    if ROOT in stage.parents or stage == ROOT:
        ap.error(f"{stage} is inside the repo: stage outside it")
    stage.mkdir(parents=True, exist_ok=True)
    srcs = [HERE / h for h in HELPERS] + [a.job]
    for f in a.files:
        srcs += sorted(p for p in f.iterdir() if p.is_file()) if f.is_dir() else [f]
    for s in srcs:
        data = s.read_bytes()
        if s.suffix in (".sh", ".py"):
            data = data.replace(b"\r\n", b"\n")
        (stage / s.name).write_bytes(data)
    job = a.job.name.split(".")[0]
    env = " ".join(shlex.quote(e) for e in a.env)
    (stage / "run.sh").write_bytes(f"""#!/bin/bash
# written by colab/compute_stage.py: run {a.job.name} as pack-run would, results into ./out
set -u
HERE=$(pwd)
cp -f "$HERE"/* /content/ 2>/dev/null
mkdir -p "$HERE/out"
cd /content
export RUN_ID={job}_$(date -u +%Y%m%dT%H%M%SZ) JOB_NAME={job} LIB_DIR=/content {env}
bash /content/{a.job.name} 2>&1 | tee "$HERE/out/job.log"
rc=${{PIPESTATUS[0]}}
for f in {RESULTS}; do [ -e /content/pb/$f ] && cp -rf /content/pb/$f "$HERE/out/"; done
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$HERE/out/gpu.txt" 2>&1
exit $rc
""".encode())
    print(f"staged {len(srcs)} files in {stage} ({time.strftime('%T')}); run:\n"
          f"  compute run --need gpu --cwd {stage} --out \"out/**\" -- bash run.sh")


if __name__ == "__main__":
    main()
