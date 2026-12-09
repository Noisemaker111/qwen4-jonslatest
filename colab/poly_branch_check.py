"""Greedy token-equality check of PolyStrata engine branches on a Colab GPU (run by job_poly_branch_check.sh).

Every arm is a fresh `strata-poly --serve` process with latest's exact args and env (latest_launch.json from
tools/latest_engine.py, paths swapped for the VM's), its own copy of the expert profile (the engine writes
the profile back), and the card's VRAM pool capped to roughly the RTX 3070's (POOL_MIB, reserve = free - POOL_MIB),
so the expert cache / CPU expert split matches what the 3070 runs.  Each arm reads each fixed prompt (the
tools/poly_bench.py 14.8K prompt and a short chat prompt) with `GEN n temperature=0` and records the tokens and the
engine's own `strata serve:` timings.  CHECKS pairs arms whose tokens must match bit for bit.

  python3 poly_branch_check.py --phase smoke|wave --bin-dir /content/pb/bin --out /content/pb/results.json
  python3 poly_branch_check.py --check-batch base,bmtp,merged --out check_batch.json   (K chats together vs alone)
  python3 poly_branch_check.py --ab base,pfo,... --out ab.json                          (speed, forced 14.8K answer)
Timings are L4 numbers, never 3070 numbers.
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

PB = Path(os.environ.get("PB", "/content/pb"))
MODEL = PB / "model/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
DF2 = PB / "dflash2"
POOL_MIB = int(os.environ.get("POOL_MIB", "6300"))

# latest's resolved launch, staged by colab/poly_branch_check_prep.py (tools/latest_engine.py: the gateway's args/env)
LATEST = latest_engine.load_record(PB / "latest_launch.json")
LATEST_ENV = {**LATEST["env"], "STRATA_LOAD_PROFILE": "1"}
PLAIN = ["--window", "1", "--lookup", "0", "--no-draft"]
DF2_ARGS = ["--dflash2", str(DF2), "--window", "8", "--batch", "0"]
DF2_ENV = {"STRATA_POLY_DF2_QUANT": "q4_0", "STRATA_POLY_DF2_CB_Q4": "1"}

# Latest's default places experts by timing (swaps into VRAM mid-answer, the prompt read's CPU share "as the
# times say"), so two identical runs can differ.  Probe arms find what has to be pinned for repeatable tokens.
NOSWAP = ["--expert-swaps", "0"]
NOSWAP_CPU0 = ["--expert-swaps", "0", "--cpu-share", "0"]
# Every branch arm runs pinned: measured on the L4 2026-12-05, latest's default differs run to run (token 0 of the
# short prompt, token 46 of the 14.8K one); --expert-swaps 0 --cpu-share 0 repeats bit for bit.  The fixed draft-cost
# table keeps MTP/lookup window sizes from following measured round times.
DET_ARGS = NOSWAP_CPU0
DET_ENV = {"STRATA_SPEC_FIXED": "1", "STRATA_SPEC_FIXED_TABLE": "14,16,18,20,22,24,26,28"}
# this wave's switches: pfs's flash pieces + int8 block order off, solo's four-row CPU kernels off (its +5% one-row arm)
PFS_OFF = {"STRATA_FATTN_PIECES": "0", "STRATA_I8M_SWZ": "0"}
NO_FA = {"STRATA_FATTN_PIECES": "0"}   # the int8 block order alone (bit-identical by its own bench)
X4_ON = {"STRATA_CPU_NO_X4": "0"}   # latest (8b0ed98) runs one-row CPU kernels; this takes 4-row batching back
# feat/exp-decode-overlap's switches (both default off): uploads ahead for a lone chat under --batch, halves beside them
B3 = ["--batch", "3"]
# latest (8b0ed98) serves with both on; these arms take them back off
AHEAD_OFF = {"STRATA_POLY_AHEAD_BATCH": "0", "STRATA_POLY_HALVES_AHEAD": "0"}
# name: (tree, env, extra args)
ARMS = {
    "det_a": ("base", {}, NOSWAP),
    "det_b": ("base", {}, NOSWAP),
    "det_cpu0_a": ("base", {}, NOSWAP_CPU0),
    "det_cpu0_b": ("base", {}, NOSWAP_CPU0),
    "plain_a": ("base", {}, PLAIN),
    "plain_b": ("base", {}, PLAIN),
    "base": ("base", {}, []),
    "base_rep": ("base", {}, []),
    "pfo": ("pfo", {}, []),
    "pfs": ("pfs", {}, []),
    "pfs_off": ("pfs", PFS_OFF, []),
    "pfs_nofa": ("pfs", NO_FA, []),
    "solo": ("solo", {}, []),
    "solo_x4": ("solo", X4_ON, []),
    "bmtp": ("bmtp", {}, []),
    "merged": ("merged", {}, []),
    "merged_x4": ("merged", X4_ON, []),
    "merged_pfs_off": ("merged", PFS_OFF, []),
    "merged_nofa": ("merged", NO_FA, []),
    "merged_nofa_x4": ("merged", {**NO_FA, **X4_ON}, []),
    # solo decode as latest serves it (--batch 3, which the one-shot A/B drops), tree `exp` = feat/exp-decode-overlap
    "b3": ("base", {}, B3),
    "exp": ("exp", {}, []),
    "exp_b3": ("exp", {}, B3),
    "b3_ahead_off": ("base", AHEAD_OFF, B3),
    "b3_win4": ("base", {}, B3 + ["--window", "4"]),
    # Prefill Leap (tree `pfl` = PolyStrata exp/prefill-leap on jons-exp-latest): upstream Strata #8211's fused int8 prompt experts
    # (STRATA_PF_FUSED=1), Qwen4's own QSA top-2,048 prompt attention under BasinKV (STRATA_POLY_QSA_PROMPT=1)
    "pfl": ("pfl", {}, []),
    "pfl_fused": ("pfl", {"STRATA_PF_FUSED": "1"}, []),
    "pfl_qsa": ("pfl", {"STRATA_POLY_QSA_PROMPT": "1"}, []),
    "pfl_all": ("pfl", {"STRATA_PF_FUSED": "1", "STRATA_POLY_QSA_PROMPT": "1"}, []),
    # PHASE=kernel (Track K): tree `k` = a kernel branch that must give latest's bits (feat/prefill-matmul-leap: the int8
    # prompt products' sums to floats without I2F)
    "k": ("k", {}, []),
}
PHASES = {
    "smoke": ["base"],
    "det": ["det_a", "det_b", "det_cpu0_a", "det_cpu0_b", "plain_a", "plain_b"],
    "wave": ["base", "base_rep", "pfo", "pfs", "pfs_off", "pfs_nofa", "solo", "solo_x4", "bmtp", "merged",
             "merged_x4", "merged_pfs_off", "merged_nofa", "merged_nofa_x4"],
    "kernel": ["base", "base_rep", "k"],
}
# (a, b, why): tokens of a and b must be identical on every prompt
CHECKS = [
    ("det_a", "det_b", "determinism with --expert-swaps 0"),
    ("det_cpu0_a", "det_cpu0_b", "determinism with --expert-swaps 0 --cpu-share 0"),
    ("plain_a", "plain_b", "determinism of plain greedy (no drafts) at defaults"),
    ("base", "base_rep", "run-to-run determinism of latest (pinned)"),
    ("pfo", "base", "prefill-overhead: refills cut instead of filled, same tokens"),
    ("pfs", "base", "prefill-speed: flash pieces past 1K rows + int8 block order, same tokens"),
    ("pfs_off", "base", "prefill-speed with both switches off equals latest"),
    ("solo", "base", "solo-decode: fused CPU down round + IQ4_XS x4 rewrite, same tokens"),
    ("solo_x4", "base", "4-row CPU kernels back on (STRATA_CPU_NO_X4=0), same tokens"),
    ("bmtp", "base", "batch-mtp branch, flag off, equals latest"),
    ("merged", "base", "all four merged equals latest"),
    ("merged_x4", "base", "all four merged + 4-row CPU kernels equals latest"),
    ("merged_pfs_off", "base", "merged with both prefill-speed switches off equals latest"),
    ("pfs_nofa", "base", "prefill-speed int8 block order alone (flash pieces off) equals latest"),
    ("merged_nofa", "base", "merged with flash pieces off equals latest"),
    ("merged_nofa_x4", "base", "merged with flash pieces off + 4-row CPU kernels equals latest"),
    ("exp", "base", "exp-decode-overlap with both switches off equals latest"),
    ("pfl", "base", "prefill-leap with every switch off equals jons-exp-latest"),
    ("k", "base", "kernel branch gives latest's tokens"),
]
PROMPTS = {"short": 256, "long": 128}
SERVE = re.compile(r"strata serve:.*?prompt\s+(\d+)\s+tokens.*?read\s+in\s+([\d.]+)\s*ms.*?(\d+)\s+generated\s+in\s+"
                   r"([\d.]+)\s*ms\s*\(([\d.]+)\s*tok/s\)(?:,\s*drafts accepted\s+(\d+)\s+of\s+(\d+))?")
LOADP = re.compile(r"load_profile\(ms\):\s*(.+)")


def gpu_mib():
    q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.split(",")
    return int(q[0]), int(q[1])


def latest_args(model, without=()):
    """Latest's exact args (latest_launch.json) with the VM's model and cores; the caller adds reserve and profile."""
    return latest_engine.shape(LATEST["args"], model=model, without=("--expert-profile", "--vram-reserve-mib", *without),
                               extra=["--threads", str(min(12, os.cpu_count() or 12))])


def run_arm(name, bin_dir, prompts, logdir):
    tree, env_add, extra = ARMS[name]
    exe = bin_dir / tree / "strata-poly"
    res = {"arm": name, "tree": tree, "env": env_add, "extra": extra, "prompts": {}}
    for pname, max_new in PROMPTS.items():
        prof = logdir / f"{name}.{pname}.eprof"
        shutil.copyfile(PB / "obl-iq4.eprof", prof)
        free, _ = gpu_mib()
        reserve = max(640, free - int(env_add.get("_POOL_MIB", POOL_MIB)))
        det = [] if name.startswith(("det_", "plain_")) else DET_ARGS
        cmd = [str(exe)] + latest_engine.override(latest_args(MODEL), det + extra) + [
            "--vram-reserve-mib", str(reserve), "--expert-profile", str(prof)]
        env = {**os.environ, **LATEST_ENV, **({} if det == [] else DET_ENV),
               **{k: v for k, v in env_add.items() if not k.startswith("_")}}
        log = logdir / f"{name}.{pname}.log"
        r = {"cmd": " ".join(cmd), "reserve_mib": reserve, "free_mib_before": free}
        t0 = time.perf_counter()
        with log.open("w") as lf:
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, text=True, env=env,
                                 bufsize=1)
            try:
                for line in p.stdout:
                    if line.startswith("READY"):
                        break
                else:
                    raise RuntimeError(f"exited before READY rc={p.poll()}")
                r["ready_s"] = round(time.perf_counter() - t0, 3)
                r["used_mib_ready"] = gpu_mib()[1]
                ids = []
                t1 = time.perf_counter()
                p.stdin.write(f"GEN {max_new} temperature=0 {prompts[pname]}\n"); p.stdin.flush()
                for line in p.stdout:
                    parts = line.split()
                    if not parts:
                        continue
                    if parts[0] == "T":
                        if not ids:
                            r["ttft_s"] = round(time.perf_counter() - t1, 3)
                        ids.append(int(parts[1]))
                    elif parts[0] == "ERR":
                        raise RuntimeError(line.strip())
                    elif parts[0] == "DONE":
                        break
                r["gen_wall_s"] = round(time.perf_counter() - t1, 3)
                r["used_mib_after"] = gpu_mib()[1]
                r["ids"] = ids
            except Exception as e:  # noqa: BLE001 - the arm's failure is a result
                r["error"] = str(e)
            finally:
                try:
                    p.stdin.write("QUIT\n"); p.stdin.flush()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait()
        text = log.read_text(errors="replace")
        m = list(SERVE.finditer(text))
        if m:
            g = m[-1].groups()
            r["serve"] = {"prompt_tokens": int(g[0]), "prefill_ms": float(g[1]), "generated": int(g[2]),
                          "decode_ms": float(g[3]), "decode_tps": float(g[4]),
                          "drafts": [int(g[5]), int(g[6])] if g[5] else None}
        lp = LOADP.search(text)
        if lp:
            r["load_profile"] = lp.group(1).strip()[:400]
        if "error" in r:
            r["log_tail"] = text[-2000:]
        res["prompts"][pname] = r
        print(f"[{time.strftime('%T')}] {name}/{pname}: ready {r.get('ready_s')} s, {len(r.get('ids', []))} tok, "
              f"serve {r.get('serve')} {r.get('error', '')}", flush=True)
    return res


# Speed A/B (PHASE=ab): latest's own config (not pinned: timing placement is part of its speed), one-shot
# reads of the 14.8K prompt made to write the pinned base's greedy answer (--follow), so every arm decodes the same
# text; arms interleaved, base and branch back to back, AB_REPS rounds, medians.
AB_ARMS = {n: a for n, a in ARMS.items() if n != "base_rep"}
AB_REPS = int(os.environ.get("AB_REPS", "3"))
STATS = re.compile(r"prompt (\d+) tokens ([\d.]+) tok/s, generated (\d+) tokens ([\d.]+) tok/s \((\w+)\); experts from "
                   r"VRAM ([\d.]+)%, CPU experts ([\d.]+) ms/token, router wait ([\d.]+) ms/token.*?(\d+) of (\d+) "
                   r"guessed tokens right")


def run_once(name, bin_dir, logdir, rep, answer_path):
    tree, env_add, extra = AB_ARMS[name]
    out = latest_args(MODEL, without=("--serve", *latest_engine.SOLO_DROP))   # one shot: --tokens/--follow, no slots
    prof = logdir / f"ab_{name}_{rep}.eprof"
    shutil.copyfile(PB / "obl-iq4.eprof", prof)
    free, _ = gpu_mib()
    n_ans = len(answer_path.read_text().split(","))
    cmd = [str(bin_dir / tree / "strata-poly")] + latest_engine.override(out, extra) + [
        "--vram-reserve-mib", str(max(640, free - POOL_MIB)), "--expert-profile", str(prof),
        "--tokens", f"@{PB / 'prompt_long.txt'}", "--follow", f"@{answer_path}", "--max-new", str(n_ans)]
    log = logdir / f"ab_{name}_{rep}.log"
    t0 = time.perf_counter()
    with log.open("w") as lf:
        got = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf, text=True,
                             env={**os.environ, **LATEST_ENV, **env_add}).stdout
    r = {"arm": name, "rep": rep, "wall_s": round(time.perf_counter() - t0, 1),
         "same_text": [int(x) for x in got.strip().split(",") if x.strip()] == [int(x) for x in answer_path.read_text().split(",")]}
    text = log.read_text(errors="replace")
    m = STATS.search(text)
    if m:
        r.update(prompt_tok_s=float(m[2]), decode_tok_s=float(m[4]), vram_hit_pct=float(m[6]),
                 cpu_expert_ms_tok=float(m[7]), router_wait_ms_tok=float(m[8]), guessed=f"{m[9]}/{m[10]}")
    else:
        r["log_tail"] = text[-1500:]
    print(f"[{time.strftime('%T')}] AB {name} rep {rep}: " + json.dumps({k: v for k, v in r.items() if k != 'log_tail'}),
          flush=True)
    return r


def ab(bin_dir, out_path, arms):
    import statistics
    base_ids = json.loads((PB / "results.json").read_text())["arms"]["base"]["prompts"]["long"]["ids"]
    ans = PB / "answer_long.txt"
    ans.write_text(",".join(map(str, base_ids)))
    logdir = PB / "ab_logs"; logdir.mkdir(exist_ok=True)
    arms = [a for a in arms if (bin_dir / AB_ARMS[a][0] / "strata-poly").exists()]
    runs = []
    for rep in range(AB_REPS):
        for name in arms:
            runs.append(run_once(name, bin_dir, logdir, rep, ans))
            out_path.write_text(json.dumps({"runs": runs}, indent=1))
    med = {}
    for name in arms:
        rs = [r for r in runs if r["arm"] == name and "prompt_tok_s" in r]
        if rs:
            med[name] = {k: round(statistics.median(r[k] for r in rs), 2)
                         for k in ("prompt_tok_s", "decode_tok_s", "cpu_expert_ms_tok", "router_wait_ms_tok")}
            med[name]["n"] = len(rs)
            med[name]["same_text"] = all(r["same_text"] for r in rs)
    out_path.write_text(json.dumps({"runs": runs, "median": med}, indent=1))
    b = med.get("base", {})
    for name, m in med.items():
        rel = {k: f"{100 * (m[k] / b[k] - 1):+.1f}%" for k in ("prompt_tok_s", "decode_tok_s") if b.get(k)}
        print(f"AB MEDIAN {name}: prefill {m['prompt_tok_s']} tok/s, decode {m['decode_tok_s']} tok/s, vs base {rel} "
              f"(n={m['n']}, forced text kept: {m['same_text']})", flush=True)


CB_SEQ = re.compile(r"check-batch: sequence (\d+): the first (\d+) of (\d+) tokens as on its own")
CB_TPS = re.compile(r"check-batch: .*?\(([\d.]+) tok/s together\)")
CB_MTP = re.compile(r"check-batch: --batch-mtp: (\d+) steps, (\d+) of (\d+) guesses right")
CB_KS = [int(k) for k in os.environ.get("CB_KS", "2,3,4").split(",")]
# CB_ENV="K=V,K=V": env every --check-batch run adds (e.g. STRATA_POLY_AHEAD_BATCH=1: steps beside a lone chat's windows)
CB_ENV = dict(kv.split("=", 1) for kv in os.environ.get("CB_ENV", "").split(",") if kv)


def check_batch(bin_dir, out_path, trees):
    """strata-poly --check-batch K (bench/check_batch_local.py on the VM): K chats alone, then together in one step;
    pinned = every chat's tokens must equal its solo greedy answer, live = latest's own placement, for tok/s."""
    prompt = (PB / "prompt_check_batch.txt").read_text().strip()
    logdir = PB / "cb_logs"; logdir.mkdir(exist_ok=True)
    rows = []
    for tree in trees:
        exe = bin_dir / tree / "strata-poly"
        if not exe.exists():
            continue
        for mode in ("pinned", "live"):
            for mtp in (False, True):
                for k in CB_KS:
                    args, out, i = latest_args(MODEL), [], 0
                    while i < len(args):
                        if args[i] == "--serve": i += 1; continue
                        if args[i] in ("--batch", "--max-context"): i += 2; continue
                        out.append(args[i]); i += 1
                    prof = logdir / f"{tree}_{mode}_{k}_{int(mtp)}.eprof"
                    shutil.copyfile(PB / "obl-iq4.eprof", prof)
                    free, _ = gpu_mib()
                    cmd = [str(exe)] + out + ["--max-context", "8192", "--batch", str(max(k, 3)),
                        "--vram-reserve-mib", str(max(640, free - POOL_MIB)), "--expert-profile", str(prof),
                        "--tokens", prompt, "--check-batch", str(k), "--max-new", "128"] + (
                        NOSWAP_CPU0 if mode == "pinned" else []) + (["--batch-mtp"] if mtp else [])
                    env = {**os.environ, **LATEST_ENV, **(DET_ENV if mode == "pinned" else {}), **CB_ENV}
                    log = logdir / f"{tree}_{mode}_k{k}{'_mtp' if mtp else ''}.log"
                    with log.open("w") as lf:
                        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
                    text = log.read_text(errors="replace")
                    seqs = CB_SEQ.findall(text)
                    m, t = CB_MTP.search(text), CB_TPS.search(text)
                    r = {"tree": tree, "mode": mode, "batch_mtp": mtp, "k": k, "rc": rc,
                         "all_match": bool(seqs) and all(a == b for _, a, b in seqs),
                         "same": [f"{a}/{b}" for _, a, b in seqs], "tok_s_together": float(t[1]) if t else None,
                         "guesses_right": f"{m[2]}/{m[3]}" if m else None}
                    if rc != 0 or not seqs:
                        r["log_tail"] = text[-1500:]
                    rows.append(r)
                    out_path.write_text(json.dumps({"rows": rows}, indent=1))
                    print(f"[{time.strftime('%T')}] CB " + json.dumps({k_: v for k_, v in r.items() if k_ != "log_tail"}),
                          flush=True)


LOGITS_REPS = ["base", "base", "k"]   # base twice: the floor (frozen placement repeats to the bit)


def logits(bin_dir, out_path, trees):
    """Frozen-expert logits of the 14.8K prompt's last 2,000 positions through BasinKV as latest serves, by
    poly_logits_dump (top-128 STPK), once per tree in order; the files' sha256 and the KLD/NLL of each vs the first.
    Equal sha = the same logits to the bit (KLD 0).  `--freeze-experts` fixes the cache split (without it two
    identical runs differ by KLD ~0.019)."""
    import hashlib
    import numpy as np
    logdir = PB / "logits"; logdir.mkdir(exist_ok=True)
    env_args = [a for k, v in LATEST_ENV.items() for a in ("--env", f"{k}={v}")]
    rows = []
    for i, tree in enumerate(trees):
        exe = bin_dir / tree / "poly_logits_dump"
        if not exe.exists():
            rows.append({"tree": tree, "error": "no poly_logits_dump"}); continue
        free, _ = gpu_mib()
        out = logdir / f"{i}_{tree}"; out.mkdir(exist_ok=True)
        cmd = [str(exe), str(MODEL), "--tokens", f"@{PB / 'prompt_long.txt'}", "--eval-from", "12800",
               "--eval-count", "2000", "--max-context", "16384", "--prompt-batch", "2048", "--format", "raw",
               "--out", str(out), "--freeze-experts", "--vram-reserve-mib", str(max(640, free - POOL_MIB)),
               "--expert-profile", str(PB / "obl-iq4.eprof"), "--threads", str(min(12, os.cpu_count() or 12)),
               ] + latest_engine.basinkv_flags(a=LATEST["args"]) + env_args
        log = logdir / f"{i}_{tree}.log"
        t0 = time.perf_counter()
        with log.open("w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        f = out / "prompt_logits.f32"
        f = f if f.is_file() else None
        r = {"tree": tree, "rc": rc, "wall_s": round(time.perf_counter() - t0, 1)}
        if f is None:
            r["log_tail"] = log.read_text(errors="replace")[-1500:]
        else:
            r["file"] = str(f)
            r["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        rows.append(r)
        out_path.write_text(json.dumps({"rows": rows}, indent=1))
        print(f"[{time.strftime('%T')}] LOGITS {json.dumps({k: v for k, v in r.items() if k != 'log_tail'})}", flush=True)
    # KLD and true-next-token NLL of each run vs the first (dense f32 [positions][vocab])
    ids = [int(x) for x in (PB / "prompt_long.txt").read_text().split(",")]
    ref = None
    for r in rows:
        if "file" not in r:
            continue
        x = np.fromfile(r["file"], dtype=np.float32)
        n_pos = 2000
        x = x.reshape(n_pos, -1)
        lp = x - x.max(1, keepdims=True); lp -= np.log(np.exp(lp).sum(1, keepdims=True))
        nxt = np.array(ids[12801:12801 + n_pos - 1])
        r["nll"] = float(-lp[np.arange(n_pos - 1), nxt].mean())
        if ref is None:
            ref = lp
        else:
            p = np.exp(ref)
            r["kld_vs_first"] = float((p * (ref - lp)).sum(1).mean())
            r["top1_same_pct"] = float(100 * (ref.argmax(1) == lp.argmax(1)).mean())
        r["same_bits_as_first"] = r["sha256"] == rows[0].get("sha256")
    out_path.write_text(json.dumps({"rows": rows}, indent=1))
    for r in rows:
        print(f"LOGITS {r['tree']}: sha {r.get('sha256', '-')[:16]} nll {r.get('nll')} kld_vs_first "
              f"{r.get('kld_vs_first')} same_bits {r.get('same_bits_as_first')}", flush=True)


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def judge(results):
    out = []
    for a, b, why in CHECKS:
        if a not in results or b not in results:
            continue
        row = {"a": a, "b": b, "why": why, "prompts": {}}
        ok = True
        for pname in PROMPTS:
            ia = results[a]["prompts"].get(pname, {}).get("ids")
            refs = [results[r]["prompts"].get(pname, {}).get("ids") for r in ([b, "base_rep"] if b == "base" else [b])
                    if r in results]
            refs = [x for x in refs if x]
            if not ia or not refs:
                row["prompts"][pname] = "missing"; ok = False; continue
            ds = [first_diff(ia, x) for x in refs]
            d = None if None in ds else ds[0]
            row["prompts"][pname] = "equal" if d is None else f"differ at token {d} of {len(ia)}"
            ok &= d is None
        row["pass"] = ok
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=list(PHASES), default="all")
    ap.add_argument("--bin-dir", type=Path, default=PB / "bin")
    ap.add_argument("--out", type=Path, default=PB / "results.json")
    ap.add_argument("--only", default="", help="comma-separated arm names instead of the phase's")
    ap.add_argument("--ab", default="", help="comma-separated AB_ARMS names: run the speed A/B instead")
    ap.add_argument("--check-batch", default="", help="comma-separated trees: run --check-batch K instead")
    ap.add_argument("--logits", default="", help="comma-separated trees in order (e.g. base,base,k): frozen logits parity")
    a = ap.parse_args()
    if a.logits:
        logits(a.bin_dir, a.out, a.logits.split(","))
        return
    if a.check_batch:
        check_batch(a.bin_dir, a.out, a.check_batch.split(","))
        return
    if a.ab:
        ab(a.bin_dir, a.out, a.ab.split(","))
        return
    prompts = {k: (PB / f"prompt_{k}.txt").read_text().strip() for k in PROMPTS}
    logdir = PB / "arm_logs"; logdir.mkdir(parents=True, exist_ok=True)
    results = json.loads(a.out.read_text()).get("arms", {}) if a.out.exists() else {}
    arms = a.only.split(",") if a.only else PHASES[a.phase]
    for name in arms:
        tree = ARMS[name][0]
        if not (a.bin_dir / tree / "strata-poly").exists():
            print(f"skip {name}: no binary for {tree}", flush=True)
            continue
        results[name] = run_arm(name, a.bin_dir, prompts, logdir)
        checks = judge(results)
        a.out.write_text(json.dumps({"arms": results, "checks": checks, "pool_mib": POOL_MIB}, indent=1))
        for c in checks:   # each check as soon as both of its arms are in
            if name in (c["a"], c["b"]):
                print(f"CHECK {'PASS' if c['pass'] else 'FAIL'} {c['a']} vs {c['b']}: {c['prompts']} ({c['why']})",
                      flush=True)
    checks = judge(results)
    a.out.write_text(json.dumps({"arms": results, "checks": checks, "pool_mib": POOL_MIB}, indent=1))
    for c in checks:
        print(f"{'PASS' if c['pass'] else 'FAIL'} {c['a']} vs {c['b']}: {c['prompts']} ({c['why']})", flush=True)


if __name__ == "__main__":
    main()
