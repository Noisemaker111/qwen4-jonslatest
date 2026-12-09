"""Correctness (and L4-relative speed) of opt/multichat-throughput on a Colab GPU (run by job_poly_multichat.sh).

  check-batch  `strata-poly --tokens <short prompt> --batch 8 --check-batch K`: K prompts answered alone, then all
               together in Engine::step(); the engine says for each how many tokens match its solo greedy run.
  serve        one `--serve --batch 8` process an arm: solo GEN of the short and the 14.8K prompt (tokens must equal
               latest's: solo decode and prefill unchanged), then N = 1/2/4/8 chats at once
               (bench/multichat_drive.py) whose tokens are compared with each prompt's solo greedy answer.
Every engine runs with latest's args and env and the VRAM pool capped to POOL_MIB (the 3070's ~6.3 GiB).
Results: $PB/multichat.json.  L4 timings are relative only, never 3070 numbers.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import latest_engine  # tools/latest_engine.py, staged next to this script
import multichat_drive as md

PB = Path(os.environ.get("PB", "/content/pb"))
MODEL = PB / "model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
POOL_MIB = int(os.environ.get("POOL_MIB", "6300"))
# latest's resolved launch, staged next to this script (tools/latest_engine.py --stage: the gateway's args/env)
LATEST = latest_engine.load_record(PB / "latest_launch.json")
LATEST_ENV = {
    **LATEST["env"],
    "STRATA_FORCE_ISA": "avx2",  # the 3900X stops at AVX2: check the kernels the 3070 PC runs, not the L4 host's AVX-512 ones
    # pinned as in poly_branch_check.py: the default moves experts by timing, so two identical runs differ
    "STRATA_SPEC_FIXED": "1", "STRATA_SPEC_FIXED_TABLE": "14,16,18,20,22,24,26,28",
}
DET_ARGS = ["--expert-swaps", "0", "--cpu-share", "0"]
UNION_OFF = {"STRATA_POLY_EXPERT_UNION": "0"}
HALVES_OFF = {"STRATA_POLY_STEP_HALVES": "0"}

# name: (tree, env, extra args)
SERVE_ARMS = {
    "base": ("mcbase", {}, []),
    "mc": ("multichat", {}, []),
    "mc_nounion": ("multichat", UNION_OFF, []),
    "mc_nohalves": ("multichat", HALVES_OFF, []),
    "mc_bmtp": ("multichat", {}, ["--batch-mtp"]),
}
CHECK_ARMS = [  # (tree, env, K, extra args)
    ("mcbase", {}, 2, []), ("multichat", {}, 2, []), ("mcbase", {}, 4, []), ("multichat", {}, 4, []),
    ("multichat", UNION_OFF, 4, []), ("mcbase", {}, 8, []), ("multichat", {}, 8, []), ("multichat", HALVES_OFF, 8, []),
    ("multichat", {}, 4, ["--batch-mtp"]), ("multichat", {}, 8, ["--batch-mtp"]),
]
PHASES = {"smoke": {"check": [("mcbase", {}, 2, []), ("multichat", {}, 2, [])], "serve": ["base", "mc"], "n": [1, 2]},
          "all": {"check": CHECK_ARMS, "serve": list(SERVE_ARMS), "n": [1, 2, 4, 8]}}
CHAT_NEW, SHORT_NEW, LONG_NEW = 96, 128, 64


def gpu_mib():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split(",")
    return int(q[0]), int(q[1])


def engine_args(serve: bool, batch: int, extra: list[str], prof: Path) -> list[str]:
    """Latest's exact args (latest_launch.json) with the VM's model and cores, `batch` slots, the 3070-sized pool, this
    run's profile copy, a pinned placement and `extra`; a --check-batch run has no --serve and a short context
    (no VMM pool: a 266K cache a slot does not fit the cap)."""
    free, _ = gpu_mib()
    over = ["--threads", str(min(12, os.cpu_count() or 12)), "--batch", str(batch),
            "--vram-reserve-mib", str(max(640, free - POOL_MIB))] + ([] if serve else ["--max-context", "8192"])
    return latest_engine.shape(LATEST["args"], model=MODEL, expert_profile=prof, without=() if serve else ("--serve",),
                               extra=over + DET_ARGS + extra)


def fresh_prof(tag: str) -> Path:
    p = PB / "mc_logs" / f"{tag}.eprof"
    shutil.copyfile(PB / "obl-iq4.eprof", p)
    return p


CB_SEQ = re.compile(r"check-batch: sequence (\d+): the first (\d+) of (\d+) tokens as on its own")
CB_TPS = re.compile(r"check-batch: .*?\(([\d.]+) tok/s together\)")
CB_ST = re.compile(r"check-batch: steps: experts from VRAM ([\d.]+)% \((\d+) of (\d+) picks\), (\d+) cached picks read "
                   r"with another row's, CPU experts ([\d.]+) ms/step")


def run_check(tree: str, env: dict, k: int, extra: list[str], ids: str) -> dict:
    exe = PB / "bin" / tree / "strata-poly"
    tag = f"cb_{tree}_{k}_{'_'.join(f'{a}{b}' for a, b in env.items()) or 'default'}{''.join(extra).replace('-', '_')}"
    cmd = [str(exe)] + engine_args(False, k, extra, fresh_prof(tag)) + [
        "--tokens", ids, "--check-batch", str(k), "--max-new", "48"]
    log = PB / "mc_logs" / f"{tag}.log"
    t0 = time.perf_counter()
    with log.open("w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, **LATEST_ENV, **env},
                            timeout=1800).returncode
    text = log.read_text(errors="replace")
    seqs = [{"seq": int(a), "same": int(b), "of": int(c)} for a, b, c in CB_SEQ.findall(text)]
    st = CB_ST.search(text)
    tps = CB_TPS.search(text)
    r = {"tree": tree, "env": env, "k": k, "extra": extra, "rc": rc, "wall_s": round(time.perf_counter() - t0, 1), "seqs": seqs,
         "all_match": bool(seqs) and all(s["same"] == s["of"] for s in seqs),
         "tok_s_together": float(tps.group(1)) if tps else None,
         "steps": {"vram_pct": float(st.group(1)), "picks": int(st.group(3)), "shared_cached": int(st.group(4)),
                   "cpu_ms_step": float(st.group(5))} if st else None}
    if not seqs:
        r["log_tail"] = text[-1500:]
    print(f"[{time.strftime('%T')}] CHECK-BATCH {tag}: {'PASS' if r['all_match'] else 'FAIL'} {seqs} "
          f"{r['tok_s_together']} tok/s {r['steps']}", flush=True)
    return r


def run_serve(name: str, prompts: dict, chat_prompts: list[list[int]], ns: list[int]) -> dict:
    tree, env, extra = SERVE_ARMS[name]
    exe = PB / "bin" / tree / "strata-poly"
    cmd = [str(exe)] + engine_args(True, max(ns), extra, fresh_prof(f"serve_{name}"))
    log = PB / "mc_logs" / f"serve_{name}.log"
    res: dict = {"arm": name, "tree": tree, "env": env, "extra": extra}
    with log.open("w") as lf:
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, text=True, bufsize=1,
                             env={**os.environ, **LATEST_ENV, **env})
        try:
            for line in p.stdout:
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError(f"exited before READY rc={p.poll()}")
            res["solo_short"] = md.solo(p, prompts["short"], SHORT_NEW)
            res["solo_long"] = md.solo(p, prompts["long"], LONG_NEW)
            res["solo_chat"] = [md.solo(p, ids, CHAT_NEW)["ids"] for ids in chat_prompts[:max(ns)]]
            res["chats"] = {}
            for n in ns:
                r = md.chats(p, chat_prompts[:n], CHAT_NEW, sample=lambda: {"gpu_used_mib": gpu_mib()[1]})
                for c in r["per_chat"]:
                    c["same_as_solo"] = md.same_prefix(c["ids"], res["solo_chat"][c["slot"]])
                    c.pop("ids")
                res["chats"][str(n)] = r
                print(f"[{time.strftime('%T')}] {name} N={n}: total {r['total_tok_s']} tok/s, per chat "
                      f"{r['per_chat_tok_s']}, p50/p95 {r['itl_p50_ms']}/{r['itl_p95_ms']} ms, same as solo "
                      f"{[c['same_as_solo'] for c in r['per_chat']]} of {CHAT_NEW}", flush=True)
        except Exception as e:  # noqa: BLE001 - the arm's failure is a result
            res["error"] = str(e)
            res["log_tail"] = log.read_text(errors="replace")[-2000:] if log.exists() else ""
        finally:
            try:
                p.stdin.write("QUIT\n"); p.stdin.flush()
            except Exception:  # noqa: BLE001
                pass
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
    for k in ("solo_short", "solo_long"):
        if k in res:
            print(f"[{time.strftime('%T')}] {name} {k}: ttft {res[k]['ttft_s']} s, decode {res[k]['decode_tps']} "
                  f"tok/s, prompt {res[k]['prompt_tps']} tok/s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=list(PHASES), required=True)
    a = ap.parse_args()
    (PB / "mc_logs").mkdir(exist_ok=True)
    text = {k: (PB / f"prompt_{k}.txt").read_text().strip() for k in ("short", "long")}
    prompts = {k: [int(t) for t in v.replace(",", " ").split()] for k, v in text.items()}
    # chat j: the long prompt's last 1,024 tokens without its first 16 * j - different prompts, one shape
    tail = prompts["long"][-1024:]
    chat_prompts = [tail[16 * j:] for j in range(8)]
    out = PB / "multichat.json"
    res = {"phase": a.phase}  # one phase's results a file: an earlier phase's pinning or arms never mix in
    res["pool_mib"] = POOL_MIB
    ph = PHASES[a.phase]
    res.setdefault("check_batch", [])
    for tree, env, k, extra in ph["check"]:
        res["check_batch"].append(run_check(tree, env, k, extra, ",".join(map(str, prompts["short"]))))
        out.write_text(json.dumps(res, indent=1))
    res.setdefault("serve", {})
    for name in ph["serve"]:
        res["serve"][name] = run_serve(name, prompts, chat_prompts, ph["n"])
        out.write_text(json.dumps(res, indent=1))
    base = res["serve"].get("base")
    for name, r in res["serve"].items():
        if name == "base" or not base:
            continue
        for k in ("solo_short", "solo_long"):
            if k in r and k in base:
                same = md.same_prefix(r[k]["ids"], base[k]["ids"])
                print(f"SOLO {'PASS' if same == len(base[k]['ids']) else 'FAIL'} {name} vs base {k}: "
                      f"{same} of {len(base[k]['ids'])} tokens equal", flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
